import os
import json
import numpy as np
import matplotlib.pyplot as plt
import glob
import pandas as pd

# المسار
DATA_DIR = os.path.join("outputs", "mediapipe", "mediapipe")

# تعريف أرقام مفاصل OpenPose BODY_25
# 8 = MidHip (الاحتياطي الاستراتيجي)
# 9 = RHip, 10 = RKnee, 11 = RAnkle
# 12 = LHip, 13 = LKnee, 14 = LAnkle
MID_HIP = 8
R_HIP, R_KNEE, R_ANKLE = 9, 10, 11
L_HIP, L_KNEE, L_ANKLE = 12, 13, 14

def calculate_angle(a, b, c):
    """حساب الزاوية"""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    if angle > 180.0: angle = 360-angle
    return angle

def main():
    json_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.json")))
    if not json_files:
        print("❌ مفيش ملفات!")
        return

    print(f"✅ جاري معالجة {len(json_files)} فريم باستخدام نقطة الـ MidHip كبديل...")

    left_angles = []
    right_angles = []
    frames = []

    for idx, json_file in enumerate(json_files):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            if not data.get('people'):
                left_angles.append(np.nan)
                right_angles.append(np.nan)
                frames.append(idx)
                continue

            flat = data['people'][0]['pose_keypoints_2d']
            
            # دالة لاستخراج النقطة (x, y)
            def get_p(i):
                # التأكد من حدود المصفوفة
                if (i*3+2) >= len(flat): return None
                # التأكد إن النقطة مش صفر والثقة مش معدومة
                if flat[i*3] == 0 and flat[i*3+1] == 0: return None
                if flat[i*3+2] < 0.1: return None # تجاهل الثقة الضعيفة جداً
                return (flat[i*3], flat[i*3+1])

            # 1. هات النقط الأساسية
            mid_hip = get_p(MID_HIP)
            
            # 2. الرجل اليمين
            r_hip = get_p(R_HIP)
            r_knee = get_p(R_KNEE)
            r_ankle = get_p(R_ANKLE)

            # (الخدعة): لو الحوض اليمين مش موجود، استخدم الـ MidHip مكانه
            hip_to_use = r_hip if r_hip else mid_hip
            
            if hip_to_use and r_knee and r_ankle:
                right_angles.append(calculate_angle(hip_to_use, r_knee, r_ankle))
            else:
                right_angles.append(np.nan)

            # 3. الرجل الشمال
            l_hip = get_p(L_HIP)
            l_knee = get_p(L_KNEE)
            l_ankle = get_p(L_ANKLE)

            # (الخدعة): لو الحوض الشمال مش موجود، استخدم الـ MidHip مكانه
            hip_to_use = l_hip if l_hip else mid_hip

            if hip_to_use and l_knee and l_ankle:
                left_angles.append(calculate_angle(hip_to_use, l_knee, l_ankle))
            else:
                left_angles.append(np.nan)
            
            frames.append(idx)

        except Exception:
            left_angles.append(np.nan)
            right_angles.append(np.nan)
            frames.append(idx)

    # --- الرسم ---
    plt.figure(figsize=(12, 6))
    
    # تنعيم الخطوط (Interpolation) عشان لو في فريمات واقعة متبانش
    l_series = pd.Series(left_angles).interpolate(method='linear', limit_direction='both')
    r_series = pd.Series(right_angles).interpolate(method='linear', limit_direction='both')
    
    # فلترة إضافية (Rolling Average) لتنعيم الحركة
    l_series = l_series.rolling(window=5, min_periods=1).mean()
    r_series = r_series.rolling(window=5, min_periods=1).mean()

    plt.plot(frames, l_series, label='Left Knee Flexion', color='blue', linewidth=2, alpha=0.8)
    plt.plot(frames, r_series, label='Right Knee Flexion', color='red', linewidth=2, alpha=0.8)
    
    plt.title('Gait Analysis Report: Knee Angles')
    plt.xlabel('Frame Number (Time)')
    plt.ylabel('Knee Angle (Degrees)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    output_img = "gait_analysis_report.png"
    plt.savefig(output_img)
    print(f"🎉 مبروك! الرسم البياني جاهز في: {output_img}")
    plt.show()

if __name__ == "__main__":
    main()