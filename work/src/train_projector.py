import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPModel, CLIPProcessor, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers import get_cosine_schedule_with_warmup
import json
from PIL import Image
from torch.optim import AdamW
from tqdm import tqdm
import random
import os
import math


CLIP_PATH = "save/fine_tuned_clip_model16"      
LLM_ID = "mistralai/Mistral-7B-Instruct-v0.3"
DATA_JSON = "fashion-dataset/data.json"
OUTPUT_DIR = "save/my_llava_projector"


BATCH_SIZE = 4          
ACCUMULATION_STEPS = 8  
EPOCHS = 8
LR = 1e-3           
WARMUP_RATIO = 0.05     

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= 1. 模型定义 (LLaVA Architecture) =================
class Projector(nn.Module):
    def __init__(self):
        super().__init__()
        # 第一层: 升维投影 (512 -> 4096)
        self.up_proj = nn.Linear(512, 4096)
        # 加个 Norm 让训练更稳
        self.norm1 = nn.LayerNorm(4096)
        
        # 激活函数
        self.act = nn.GELU()
        
        # 第二层: 特征变换 (4096 -> 4096)
        self.dense = nn.Linear(4096, 4096)
        # 第二个 Norm
        self.norm2 = nn.LayerNorm(4096)

    def forward(self, x):
        # 1. 先把维度对齐到 LLM 空间
        x = self.up_proj(x)
        x = self.norm1(x)
        
        # 2. 残差连接核心逻辑: y = f(x) + x
        # 这里的 x 已经是 4096 维了，作为 identity
        identity = x
        
        # 计算 f(x)
        out = self.act(x)
        out = self.dense(out)
        
        # 相加并归一化
        return self.norm2(out + identity)
class CustomLLaVA(nn.Module):
    def __init__(self, clip_path, llm_id):
        super().__init__()
        
        print(" 正在构建模型架构...")
        
        # A. 视觉塔 (Frozen)
        self.clip = CLIPModel.from_pretrained(clip_path).to(device)
        self.clip.vision_model.requires_grad_(False)
        
        # B. 语言塔 (Frozen, 4-bit)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_id,
            quantization_config=bnb_config,
            device_map={"": 0} 
        )
        self.llm.requires_grad_(False)
        
        # C. 投影层 (Trainable)
        # 使用更深一点的 MLP: Linear -> GELU -> Linear
        self.vision_dim = self.clip.config.projection_dim # 512
        self.text_dim = self.llm.config.hidden_size       # 4096
        
        self.projector = Projector().to(device)
        
        # 初始化权重 (好的初始化能加速收敛)
        for m in self.projector.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, pixel_values, input_ids, attention_mask, labels=None):
        # 1. 提取视觉特征
        with torch.no_grad():
            img_feats = self.clip.get_image_features(pixel_values)
            img_feats = img_feats / img_feats.norm(p=2, dim=-1, keepdim=True)
        
        # 2. 投影 (Visual Alignment)
        img_embeds = self.projector(img_feats).unsqueeze(1) # [B, 1, 4096]
        
        # 3. 文本 Embedding
        inputs_embeds = self.llm.model.embed_tokens(input_ids)
        
        # 类型对齐 (关键修复)
        img_embeds = img_embeds.to(inputs_embeds.dtype)
        
        # 4. 拼接
        inputs_embeds = torch.cat([img_embeds, inputs_embeds], dim=1)
        
        # 5. 调整 Mask 和 Labels
        if labels is not None:
            img_labels = torch.full((labels.shape[0], 1), -100).to(device)
            labels = torch.cat([img_labels, labels], dim=1)
            
        ones = torch.ones(attention_mask.shape[0], 1).to(device)
        attention_mask = torch.cat([ones, attention_mask], dim=1)
        
        return self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels
        )

# ================= 2. 数据集 (Data Pipeline) =================
class InstructionDataset(Dataset):
    def __init__(self, json_file, clip_processor, tokenizer):
        with open(json_file, 'r') as f:
            self.data = json.load(f)
        self.clip_processor = clip_processor
        self.tokenizer = tokenizer
        
        # 多样化指令，增加泛化能力
        self.prompts = [
            "Describe this image.",
            "What is this product?",
            "Provide a detailed caption.",
            "Analyze the visual features of this item."
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 图片
        try:
            image = Image.open(item['image']).convert("RGB")
            pixel_values = self.clip_processor(images=image, return_tensors="pt")['pixel_values'].squeeze(0)
        except:
            return self.__getitem__((idx + 1) % len(self.data))
        
        # 文本
        prompt = random.choice(self.prompts)
        caption = item['caption']
        
        # Mistral 格式
        text = f"[INST] {prompt} [/INST] {caption}" + self.tokenizer.eos_token
        
        encoded = self.tokenizer(
            text, max_length=128, padding="max_length", truncation=True, return_tensors="pt"
        )
        
        return {
            "pixel_values": pixel_values,
            "input_ids": encoded.input_ids.squeeze(0),
            "attention_mask": encoded.attention_mask.squeeze(0),
            "labels": encoded.input_ids.squeeze(0) # 自回归训练
        }

# ================= 3. 训练循环 (Training Loop) =================
def train():
    print(" 初始化环境...")
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    
    tokenizer = AutoTokenizer.from_pretrained(LLM_ID)
    tokenizer.pad_token = tokenizer.eos_token
    clip_processor = CLIPProcessor.from_pretrained(CLIP_PATH)
    
    model = CustomLLaVA(CLIP_PATH, LLM_ID)
    model.train() # 开启 Dropout
    
    dataset = InstructionDataset(DATA_JSON, clip_processor, tokenizer)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    
    # 优化器
    optimizer = AdamW(model.projector.parameters(), lr=LR, weight_decay=0.01)
    
    # 学习率调度器 (Scheduler) - 关键！
    total_steps = len(dataloader) * EPOCHS // ACCUMULATION_STEPS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=int(total_steps * WARMUP_RATIO), 
        num_training_steps=total_steps
    )
    
    print(f" 开始训练 (Total Steps: {total_steps})...")
    
    optimizer.zero_grad()
    global_step = 0
    
    for epoch in range(EPOCHS):
        total_loss = 0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}")
        
        for step, batch in enumerate(progress_bar):
            # 1. 数据上车
            pixel_values = batch['pixel_values'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # 2. 前向计算
            outputs = model(pixel_values, input_ids, attention_mask, labels)
            loss = outputs.loss / ACCUMULATION_STEPS
            
            # 3. 反向传播
            loss.backward()
            
            # 4. 梯度更新 (带梯度裁剪)
            if (step + 1) % ACCUMULATION_STEPS == 0:
                # 梯度裁剪：防止 loss 突然飞升
                torch.nn.utils.clip_grad_norm_(model.projector.parameters(), max_norm=1.0)
                
                optimizer.step()
                scheduler.step() # 更新学习率
                optimizer.zero_grad()
                global_step += 1
            
            current_loss = loss.item() * ACCUMULATION_STEPS
            total_loss += current_loss
            progress_bar.set_postfix({"loss": f"{current_loss:.4f}", "lr": f"{scheduler.get_last_lr()[0]:.6f}"})
            
        avg_loss = total_loss / len(dataloader)
        print(f"\n Epoch {epoch+1} 完成 | 平均 Loss: {avg_loss:.4f}")
        
        # 保存权重
        save_path = os.path.join(OUTPUT_DIR, f"projector_epoch_{epoch+1}.pt")
        torch.save(model.projector.state_dict(), save_path)
        print(f" 权重已保存: {save_path}\n")

if __name__ == "__main__":
    train()