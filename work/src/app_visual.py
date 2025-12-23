import streamlit as st
import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from PIL import Image
import json
import os
import gc

# ================= 配置区 =================
CLIP_MODEL_PATH = "save/fine_tuned_clip_model16" 
LLM_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"
PROJECTOR_WEIGHT = "save/my_llava_projector/projector_epoch_4.pt"
INDEX_FILE = "offline_data/image_embeddings.pt"
DATA_FILE = "offline_data/indexed_data.json"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= 1. 定义 Projector =================
class Projector(nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj = nn.Linear(512, 4096)
        self.norm1 = nn.LayerNorm(4096)
        self.act = nn.GELU()
        self.dense = nn.Linear(4096, 4096)
        self.norm2 = nn.LayerNorm(4096)

    def forward(self, x):
        x = self.up_proj(x)
        x = self.norm1(x)
        identity = x
        out = self.act(x)
        out = self.dense(out)
        return self.norm2(out + identity)

# ================= 2. 资源加载 =================
@st.cache_resource
def load_system():
    torch.cuda.empty_cache()
    gc.collect()
    
    status_container = st.status("系统启动中...", expanded=True)
    try:
        if not os.path.exists(INDEX_FILE):
            status_container.error("缺少 image_embeddings.pt")
            st.stop()
            
        status_container.write(" 正在加载 CLIP...")
        try:
            clip_model = CLIPModel.from_pretrained(CLIP_MODEL_PATH, use_safetensors=True).to(device)
        except:
            clip_model = CLIPModel.from_pretrained(CLIP_MODEL_PATH).to(device)
        clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_PATH)
        clip_model.eval()

        status_container.write(f" 正在加载 LLM ({LLM_MODEL_ID})...")
        tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_ID)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        llm = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL_ID,
            quantization_config=bnb_config,
        )

        status_container.write(" 正在连接视觉神经 (Projector)...")
        projector = Projector().to(device)
        state_dict = torch.load(PROJECTOR_WEIGHT, map_location=device)
        clean_state_dict = {k.replace("projector.", "") if k.startswith("projector.") else k: v for k, v in state_dict.items()}
        projector.load_state_dict(clean_state_dict, strict=False)
        projector.eval().to(torch.float16) 

        status_container.write(" 正在读取库存数据库...")
        image_index = torch.load(INDEX_FILE, map_location=device)
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
            
        status_container.update(label="系统就绪！", state="complete", expanded=False)
        return clip_model, clip_processor, llm, tokenizer, projector, image_index, dataset

    except Exception as e:
        status_container.update(label="启动失败", state="error")
        st.error(f"详细错误信息: {str(e)}")
        st.stop()

clip_model, clip_processor, llm_model, llm_tokenizer, projector, image_index, dataset = load_system()

# ================= 3. 核心逻辑：分批生成 =================

def search_by_text(query_text, top_k=3):
    with torch.no_grad():
        inputs = clip_processor(text=[query_text], return_tensors="pt")
        feat = clip_model.get_text_features(inputs['input_ids'].to(device), inputs['attention_mask'].to(device))
        feat /= feat.norm(p=2, dim=-1, keepdim=True)
        sims = (feat @ image_index.T).squeeze(0)
        return sims.topk(top_k)

def search_by_image(query_image, top_k=3):
    with torch.no_grad():
        inputs = clip_processor(images=query_image, return_tensors="pt")
        feat = clip_model.get_image_features(inputs['pixel_values'].to(device))
        feat /= feat.norm(p=2, dim=-1, keepdim=True)
        sims = (feat @ image_index.T).squeeze(0)
        return sims.topk(top_k)

def generate_single_item_comment(user_query, item_idx_tensor, dataset, stage):
    """
    单次生成的原子函数。
    """
    with torch.no_grad():
        item_idx = item_idx_tensor.item()
        
        target_vector = image_index[item_idx].unsqueeze(0).to(device).to(torch.float16)
        visual_embeds = projector(target_vector).unsqueeze(1)
        
        item_data = dataset[item_idx]
        caption = item_data.get('caption', item_data.get('text', 'No description'))
        
        if stage == "First":
            role_instruction = "This is the **Best Match** (Rank 1). Explain enthusiastically why it fits the user's request based on its look and features."
        elif stage == "Next":
            role_instruction = "This is an **Alternative Option**. Briefly compare it or mention how it offers a different style/vibe."
        elif stage == "End":
            role_instruction = "This is the **Final Option**. Summarize its key trait and give a polite closing remark to the shopper."
        else:
            role_instruction = "Describe this item."

        full_prompt = f"""[INST] You are a professional fashion stylist.
User Request: "{user_query}"

Current Item Description: {caption}
Visual Context: The image embedding of this specific item is provided.

Task: {role_instruction}
Keep it concise (around 40-60 words) and natural.
[/INST]"""
        
        text_inputs = llm_tokenizer(full_prompt, return_tensors="pt").to(device)
        text_embeds = llm_model.model.embed_tokens(text_inputs.input_ids)
        inputs_embeds = torch.cat([visual_embeds, text_embeds], dim=1)
        
        text_mask = text_inputs.attention_mask
        visual_mask = torch.ones((visual_embeds.shape[0], visual_embeds.shape[1]), device=device)
        attention_mask = torch.cat([visual_mask, text_mask], dim=1)
        
        outputs = llm_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=300, 
            do_sample=True,
            temperature=0.7,
            pad_token_id=llm_tokenizer.pad_token_id 
        )
       
        return llm_tokenizer.decode(outputs[0], skip_special_tokens=True)

# ================= 4. 界面 (修复状态重置问题) =================

st.set_page_config(page_title="AI 导购", layout="wide")
st.title(" Visual RAG: Step-by-Step Shopping")

# --- 核心修复: 初始化 Session State ---
# 我们使用 search_state 来持久化存储“当前正在展示什么”
# 这样即使按钮点击结束，或者用户切换其他交互，内容依然保留
if "search_state" not in st.session_state:
    st.session_state.search_state = {
        "active_mode": None,  # 'text' 或 'image'
        "query_data": None,   # 存储文本查询词 或 图片对象
        "indices": None       # 存储搜索到的结果索引
    }

st.markdown("""
<style>
    .step-container { border-left: 4px solid #ff4b4b; padding-left: 20px; margin-bottom: 20px; }
    .stImage { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs([" 文本搜款", " 以图搜款"])

def display_results_in_batches(user_query, indices):
    """
    负责渲染结果。这个函数现在只负责‘画’，不负责‘算’。
    """
    stages = ["First", "Next", "End"]
    
    result_container = st.container()
    
    with result_container:
        st.divider()
        st.subheader(" 导购推荐流程")
        
        for i, idx in enumerate(indices):
            if i >= 3: break 
            
            stage_label = stages[i]
            item_idx = idx.item()
            item_data = dataset[item_idx]
            
            with st.container():
                st.markdown(f"#### {stage_label}: Rank {i+1}")
                col_img, col_txt = st.columns([1, 2])
                
                with col_img:
                    try:
                        st.image(item_data['image'], width='stretch')
                    except:
                        st.error("Image Error")
                
                with col_txt:
                    # 注意：这里如果想要交互（如展开详情）不重新触发 LLM 生成，
                    # 还需要进一步把 generated text 也存进 session_state。
                    # 目前为了保持代码简洁，暂时每次刷新都会重新生成评论。
                    with st.spinner(f"正在分析第 {i+1} 件商品..."):
                        comment = generate_single_item_comment(user_query, idx, dataset, stage_label)
                        
                        st.info(comment)
                        with st.expander("原始描述 (Caption)"):
                            st.caption(item_data.get('caption', item_data.get('text', '')))
                
                st.markdown("---") 

# --- Tab 1 Logic ---
with tab1:
    text_query = st.text_input("想要买什么？", "Vintage denim jacket")
    
    # 按钮只负责更新状态
    if st.button("开始导购", key="txt_btn"):
        values, indices = search_by_text(text_query, top_k=3)
        st.session_state.search_state = {
            "active_mode": "text",
            "query_data": text_query,
            "indices": indices
        }
    
    # 渲染逻辑独立于按钮，只要状态是 text 就显示
    if st.session_state.search_state["active_mode"] == "text" and st.session_state.search_state["indices"] is not None:
        display_results_in_batches(st.session_state.search_state["query_data"], st.session_state.search_state["indices"])

# --- Tab 2 Logic ---
with tab2:
    uploaded_file = st.file_uploader("上传参考图", type=["jpg", "png", "jpeg"])
    
    if uploaded_file:
        # 按钮只负责更新状态
        if st.button("开始导购", key="img_btn"):
            image = Image.open(uploaded_file).convert("RGB")
            values, indices = search_by_image(image, top_k=3)
            st.session_state.search_state = {
                "active_mode": "image",
                "query_data": image, # 存入 PIL Image 对象
                "indices": indices
            }

    # 渲染逻辑独立于按钮，只要状态是 image 就显示
    if st.session_state.search_state["active_mode"] == "image" and st.session_state.search_state["indices"] is not None:
        # 回显用户上传的图
        query_img = st.session_state.search_state["query_data"]
        if isinstance(query_img, Image.Image):
            st.image(query_img, width=150, caption="您的参考图")

        display_results_in_batches("matches this image style", st.session_state.search_state["indices"])