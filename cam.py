import cv2

# محاولة فتح الكاميرا بالرقم 0
cap = cv2.VideoCapture(0)

print("-" * 30)

# التأكد من نجاح فتح الكاميرا
if cap.isOpened():
    print("الكاميرا سليمة وشغالة ✅")
else:
    print("الكمبيوتر مش شايف الكاميرا ❌")

# إغلاق الكاميرا
cap.release()
print("-" * 30)
