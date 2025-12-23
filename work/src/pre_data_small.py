import pandas as pd
import os
import json

dataset_path="myntradataset"

images_dir = os.path.join(dataset_path, "images")
styles_csv = os.path.join(dataset_path, "styles.csv")
output_json = "data.json"


def create_dataset_json():
    print(f"读取 CSV 文件: {styles_csv}")
    
    
    try:
        df = pd.read_csv(styles_csv, on_bad_lines='skip')
    except Exception as e:
        print(f"读取CSV失败，尝试手动指定路径。错误: {e}")
        return

    print(f"CSV 包含 {len(df)} 行数据。正在开始清洗和匹配图片...")

    valid_data = []
    missing_count = 0
    
    # 2. 遍历每一行
    for index, row in df.iterrows():
        try:
            item_id = str(row['id'])
            image_filename = item_id + ".jpg"
            image_path = os.path.join(images_dir, image_filename)
            
            if not os.path.exists(image_path):
                missing_count += 1
                continue
            
            gender = str(row['gender']) if pd.notna(row['gender']) else ""
            color = str(row['baseColour']) if pd.notna(row['baseColour']) else ""
            category = str(row['articleType']) if pd.notna(row['articleType']) else ""
            name = str(row['productDisplayName']) if pd.notna(row['productDisplayName']) else ""
            usage = str(row['usage']) if pd.notna(row['usage']) else ""

            
            caption = f"{color} {gender} {category} for {usage}: {name}"
            
            
            caption = " ".join(caption.split())

            # 5. 添加到列表
            valid_data.append({
                "image": image_path,  # 保存绝对路径，训练时直接读
                "caption": caption
            })

            if index % 5000 == 0:
                print(f"已处理 {index} 行...")

        except Exception as e:
            print(f"跳过行 {index}: {e}")
            continue

    
    print(f"\n处理完成！")
    print(f"原始数据: {len(df)} 条")
    print(f"图片缺失: {missing_count} 条")
    print(f"有效数据: {len(valid_data)} 条")
    
    

    with open(os.path.join(dataset_path, output_json), 'w', encoding='utf-8') as f:
        json.dump(valid_data, f, indent=4, ensure_ascii=False)
    
    print(f"训练数据已保存至: {output_json}")
    

if __name__ == "__main__":
    create_dataset_json()