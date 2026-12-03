import os
import json
import numpy as np
import matplotlib.pyplot as plt
import glob
import pandas as pd
from scipy.signal import find_peaks

# المسار
DATA_DIR = os.path.join("outputs", "mediapipe", "mediapipe")

# تعريف أرقام مفاصل OpenPose BODY_25
MID_HIP = 8
R_HIP, R_KNEE, R_ANKLE = 9, 10, 11
L_HIP, L_KNEE, L_ANKLE = 12, 13, 14
R_HEEL, L_HEEL = 24, 21  # كعب الرجل (لو متاحين)

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    if angle > 180.0: angle = 360-angle
    return angle

def calculate_distance(p1, p2):
    """حساب المسافة بين نقطتين"""
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def main():
    json_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.json")))
    if not json_files:
        print("❌ !")
        return

    print(f"📊 running {len(json_files)} ...")

    left_angles = []
    right_angles = []
    step_lengths = [] # المسافة بين الكاحلين
    frames = []

    for idx, json_file in enumerate(json_files):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            if not data.get('people'):
                left_angles.append(np.nan)
                right_angles.append(np.nan)
                step_lengths.append(np.nan)
                frames.append(idx)
                continue

            flat = data['people'][0]['pose_keypoints_2d']
            
            def get_p(i):
                if (i*3+2) >= len(flat): return None
                if flat[i*3] == 0 and flat[i*3+1] == 0: return None
                if flat[i*3+2] < 0.1: return None
                return (flat[i*3], flat[i*3+1])

            # نقاط الحساب
            mid_hip = get_p(MID_HIP)
            
            # اليمين
            r_hip = get_p(R_HIP)
            r_knee = get_p(R_KNEE)
            r_ankle = get_p(R_ANKLE)
            hip_to_use_r = r_hip if r_hip else mid_hip
            
            # الشمال
            l_hip = get_p(L_HIP)
            l_knee = get_p(L_KNEE)
            l_ankle = get_p(L_ANKLE)
            hip_to_use_l = l_hip if l_hip else mid_hip

            # حساب الزوايا
            if hip_to_use_r and r_knee and r_ankle:
                right_angles.append(calculate_angle(hip_to_use_r, r_knee, r_ankle))
            else:
                right_angles.append(np.nan)

            if hip_to_use_l and l_knee and l_ankle:
                left_angles.append(calculate_angle(hip_to_use_l, l_knee, l_ankle))
            else:
                left_angles.append(np.nan)
            
            # حساب طول الخطوة (Step Length) - المسافة بين الكاحلين
            if r_ankle and l_ankle:
                dist = calculate_distance(r_ankle, l_ankle)
                step_lengths.append(dist)
            else:
                step_lengths.append(np.nan)

            frames.append(idx)

        except Exception:
            left_angles.append(np.nan)
            right_angles.append(np.nan)
            step_lengths.append(np.nan)
            frames.append(idx)

    # --- مرحلة تحليل البيانات (Post-Processing) ---
    
    # تنعيم البيانات
    r_series = pd.Series(right_angles).interpolate().rolling(window=5, min_periods=1).mean()
    l_series = pd.Series(left_angles).interpolate().rolling(window=5, min_periods=1).mean()
    step_series = pd.Series(step_lengths).interpolate().rolling(window=5, min_periods=1).mean()

    # حساب عدد الخطوات (بناءً على قمم زاوية الركبة)
    # distance=20 يعني لازم يكون بين الخطوة والتانية 20 فريم على الأقل عشان ميعزش غلط
    peaks_r, _ = find_peaks(r_series.fillna(0), height=140, distance=20)
    peaks_l, _ = find_peaks(l_series.fillna(0), height=140, distance=20)
    
    total_steps = len(peaks_r) + len(peaks_l)
    
    # حساب الزمن
    fps = 30.0 # افترضنا 30 فريم في الثانية
    duration_sec = len(frames) / fps
    duration_min = duration_sec / 60.0
    
    # حساب الـ Cadence (خطوة في الدقيقة)
    cadence = 0
    if duration_min > 0:
        cadence = total_steps / duration_min

    # حساب متوسط طول الخطوة (بالبكسل)
    avg_step_len_px = step_series.mean()

    # --- طباعة التقرير ---
    print("\n" + "="*40)
    print("📋 GAIT ANALYSIS REPORT (Summary)")
    print("="*40)
    print(f"⏱️  Duration:      {duration_sec:.2f} sec")
    print(f"👣 Total Steps:     {total_steps}")
    print(f"🏃 Cadence:         {cadence:.1f} steps/min")
    print(f"📏 Avg Step Length: {avg_step_len_px:.1f} pixels (Need calibration for cm)")
    print(f"📐 Max Knee Flexion (R): {r_series.min():.1f}°")
    print(f"📐 Max Knee Flexion (L): {l_series.min():.1f}°")
    print("="*40 + "\n")

    # --- الرسم ---
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    plt.plot(frames, l_series, label='Left Knee', color='blue')
    plt.plot(frames, r_series, label='Right Knee', color='red')
    # رسم علامات عند كل خطوة
    plt.plot(peaks_r, r_series[peaks_r], "rx", label='Right Step')
    plt.plot(peaks_l, l_series[peaks_l], "bx", label='Left Step')
    plt.title('Knee Angles & Step Detection')
    plt.ylabel('Angle (deg)')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(frames, step_series, color='green', label='Step Width (Ankle dist)')
    plt.title('Step Length (Pixel Distance)')
    plt.xlabel('Frame')
    plt.ylabel('Distance (px)')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig("gait_metrics_report.png")
    print(" report saved   : gait_metrics_report.png")
    plt.show()

if __name__ == "__main__":
    main()