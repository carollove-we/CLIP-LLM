import streamlit as st
import torch
from transformers import CLIPModel, CLIPProcessor
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image
import json
import os

# 1. 模型路径
CLIP_MODEL_PATH = "save/fine_tuned_clip_model16" 
LLM_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"

# 2. 离线索引文件路径
INDEX_FILE = "offline_data/image_embeddings.pt"
DATA_FILE = "offline_data/indexed_data.json"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def load_system():
    print(" System Booting...")
    
    # 0. 检查索引文件是否存在
    if not os.path.exists(INDEX_FILE) or not os.path.exists(DATA_FILE):
        st.error(f" 错误: 找不到离线索引文件！\n请先运行 'python offline_indexer.py' 生成它们。")
        st.stop()

    # A. 加载 CLIP 模型
    print(f"Loading CLIP from {CLIP_MODEL_PATH}...")
    try:
        clip_model = CLIPModel.from_pretrained(CLIP_MODEL_PATH, use_safetensors=True).to(device)
    except:
        clip_model = CLIPModel.from_pretrained(CLIP_MODEL_PATH).to(device)
    clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_PATH)
    clip_model.eval()

    # B. 加载 LLM 模型
    print(f"Loading LLM: {LLM_MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_ID)
    llm = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    
    # C. 加载离线索引 (核心修改：秒级加载)
    print("Loading Pre-computed Index...")
    
    # 1. 读取向量矩阵
    # map_location=device 确保直接加载到显卡上，准备计算
    image_index = torch.load(INDEX_FILE, map_location=device)
    
    # 2. 读取元数据列表
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
        
    print(f"System Ready! Loaded {len(dataset)} items.")
    
    return clip_model, clip_processor, llm, tokenizer, image_index, dataset

# 执行加载
clip_model, clip_processor, llm_model, llm_tokenizer, image_index, dataset = load_system()

# ================= 2. 核心逻辑函数 =================

def search_by_text(query_text, top_k=3):
    """文本 -> 图像索引"""
    with torch.no_grad():
        inputs = clip_processor(text=[query_text], return_tensors="pt")
        feat = clip_model.get_text_features(
            inputs['input_ids'].to(device), inputs['attention_mask'].to(device)
        )
        feat /= feat.norm(p=2, dim=-1, keepdim=True)
        # 直接使用加载进来的 image_index 进行矩阵乘法
        sims = (feat @ image_index.T).squeeze(0)
        return sims.topk(top_k)

def search_by_image(query_image, top_k=3):
    """图片 -> 图像索引 (以图搜图)"""
    with torch.no_grad():
        inputs = clip_processor(images=query_image, return_tensors="pt")
        feat = clip_model.get_image_features(inputs['pixel_values'].to(device))
        feat /= feat.norm(p=2, dim=-1, keepdim=True)
        # 直接使用加载进来的 image_index 进行矩阵乘法
        sims = (feat @ image_index.T).squeeze(0)
        return sims.topk(top_k)

def generate_response(user_input_type, user_content, retrieved_items):
    """使用 LLM 生成自然语言回复"""
    context_str = ""
    for i, item in enumerate(retrieved_items):
        context_str += f"[Product {i+1}]: {item['caption']}\n"

    system_prompt = "You are a helpful AI fashion shopping assistant. Respond based ONLY on the retrieved inventory context."

    if user_input_type == "text":
        user_prompt = f"User asked: '{user_content}'.\n\nInventory Matches:\n{context_str}\n\nRecommend these products naturally."
    else:
        user_prompt = f"User uploaded an image looking for similar styles.\n\nWe found these visually similar items in Inventory:\n{context_str}\n\nTell the user we found these matching styles and describe them based on the text above."

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    input_ids = llm_tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(device)
    terminators = [llm_tokenizer.eos_token_id]

    outputs = llm_model.generate(
        input_ids, max_new_tokens=256, eos_token_id=terminators, do_sample=True, temperature=0.6, top_p=0.9
    )
    return llm_tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=True)

# ================= 3. Streamlit 界面布局 =================

st.set_page_config(page_title="AI Fashion Bot", layout="wide")

st.title(" Multimodal AI Shopping Assistant")
st.markdown("Supported by **CLIP (Vision)** & **Mistral v0.3 (Language)**")

# 使用 Tab 分页来切换搜索模式
tab1, tab2 = st.tabs([" Search by Text", "📷 Search by Image"])

# --- Tab 1: 文本搜索 ---
with tab1:
    text_query = st.text_input("Describe what you want:", "Red summer floral dress")
    if st.button("Search Text"):
        with st.spinner('Thinking...'):
            # 1. 搜索
            values, indices = search_by_text(text_query)
            
            # 2. 整理结果
            results = [dataset[idx.item()] for idx in indices]
            
            # 3. LLM 生成
            ai_reply = generate_response("text", text_query, results)
            
            # 4. 展示
            st.chat_message("assistant").write(ai_reply)
            
            cols = st.columns(3)
            for i, item in enumerate(results):
                with cols[i]:
                    # 显示图片 (此时不需要再读原图路径进行计算了，只是为了显示)
                    try:
                        st.image(item['image'], caption=f"Match {i+1}")
                    except:
                        st.error("Image file missing")

# --- Tab 2: 图片搜索 ---
with tab2:
    uploaded_file = st.file_uploader("Upload an image to find similar items:", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Your Upload", width=250)
        
        if st.button("Find Similar Styles"):
            with st.spinner('Analyzing visual features...'):
                # 1. 搜索
                values, indices = search_by_image(image)
                
                # 2. 整理结果
                results = [dataset[idx.item()] for idx in indices]
                
                # 3. LLM 生成
                ai_reply = generate_response("image", "User Uploaded Image", results)
                
                # 4. 展示
                st.chat_message("assistant").write(ai_reply)
                
                cols = st.columns(3)
                for i, item in enumerate(results):
                    with cols[i]:
                        try:
                            st.image(item['image'], caption=f"Visually Similar {i+1}")
                        except:
                            st.error("Image file missing")

# 侧边栏状态
with st.sidebar:
    st.success("System Status: Online ")
    st.info(f"Loaded {len(dataset)} items from offline index.")