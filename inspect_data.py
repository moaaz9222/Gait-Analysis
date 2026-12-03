import os
import json
import glob

# المسار
DATA_DIR = os.path.join("outputs", "mediapipe", "mediapipe")

def main():
    # هات أول ملف JSON يقابلك
    json_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.json")))
    
    if not json_files:
        print("❌ مفيش ملفات خالص!")
        return

    target_file = json_files[0]
    print(f"🧐 بفحص الملف: {target_file}")

    with open(target_file, 'r') as f:
        data = json.load(f)

    if not data.get('people'):
        print("⚠️ الملف فاضي (مفيش people found)")
        return

    # هات قائمة النقاط
    keypoints = data['people'][0]['pose_keypoints_2d']
    total_nums = len(keypoints)
    num_points = total_nums // 3

    print(f"📊 عدد النقاط المكتشفة: {num_points} نقطة")
    print("-" * 40)
    print("ID\tX\t\tY\t\tConf")
    print("-" * 40)

    # اطبع كل نقطة برقمها عشان نعرف الركبة فين
    for i in range(num_points):
        x = keypoints[i * 3]
        y = keypoints[i * 3 + 1]
        c = keypoints[i * 3 + 2]
        
        # لو النقطة موجودة (مش صفار) حط علامة ✅
        status = "✅" if x > 0 and c > 0 else "❌"
        print(f"{i}\t{x:.2f}\t{y:.2f}\t{c:.2f}\t{status}")

if __name__ == "__main__":
    main()