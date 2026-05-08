import cv2

# فتح الكاميرا (رقم 0 بيشير للكاميرا الافتراضية بتاعت اللاب توب)
cap = cv2.VideoCapture(0)

# التأكد إن الكاميرا فتحت بشكل سليم
if not cap.isOpened():
    print("في مشكلة.. مش قادر أفتح الكاميرا!")
    exit()

# الحصول على أبعاد الفريم (العرض والطول) من الكاميرا
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# تحديد الـ Codec واسم الملف اللي هيتحفظ
# بنستخدم XVID لأنه مستقر جداً وبيطلع مساحة كويسة مع صيغة avi
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('tracking_video.avi', fourcc, 20.0, (frame_width, frame_height))

print("جاري التسجيل... اضغط على حرف 'q' عشان توقف التسجيل وتحفظ الفيديو.")

while True:
    # قراءة فريم بفريم من الكاميرا
    ret, frame = cap.read()
    
    if not ret:
        print("مش قادر أقرأ الفريمات من الكاميرا.. جاري الخروج.")
        break

    # كتابة الفريم في ملف الفيديو
    out.write(frame)

    # عرض الفيديو قدامك على الشاشة عشان تشوف اللي بتسجله
    cv2.imshow('Camera Recording', frame)

    # لو ضغطت على حرف 'q' في الكيبورد، حلقة التسجيل هتقف
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# تحرير الموارد وقفل الكاميرا والملف
cap.release()
out.release()
cv2.destroyAllWindows()
print("تم حفظ الفيديو بنجاح باسم: tracking_video.avi")