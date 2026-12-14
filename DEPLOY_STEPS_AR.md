# خطوات نشر التطبيق على الإنترنت (Streamlit Community Cloud)

المجلد الجاهز للرفع: `C:\Users\aalhn\Downloads\ML_Production_App\vtm_deploy`

---

## الجزء 1: إنشاء حساب GitHub (إذا لم يكن لديك حساب)

1. افتح https://github.com واضغط **Sign up**.
2. أدخل بريدك الإلكتروني، وكلمة مرور، واسم مستخدم (Username).
3. أكّد البريد بالرمز الذي يصلك.

## الجزء 2: إنشاء مستودع (Repository)

1. بعد تسجيل الدخول اضغط **+** أعلى يمين الصفحة، ثم **New repository**.
2. **Repository name:** مثلاً `volve-production-lab` (حروف إنجليزية بدون مسافات).
3. اختر **Public**. الخطة المجانية في Streamlit تحتاج مستودعاً عاماً.
4. **لا** تضع علامة على "Add a README file"، لأن المجلد فيه README جاهز.
5. اضغط **Create repository**.

## الجزء 3: رفع الملفات

1. في صفحة المستودع الجديد اضغط الرابط **uploading an existing file**،
   أو اضغط **Add file** ثم **Upload files**.
2. افتح مجلد `vtm_deploy` في مستكشف الملفات.
3. حدّد **كل محتويات** المجلد (Ctrl + A) واسحبها إلى صفحة GitHub.
   - اسحب ما بداخل المجلد، وليس المجلد `vtm_deploy` نفسه.
   - المحتويات تشمل المجلدات `vtm`, `data`, `.streamlit`, `tests` والملفات `streamlit_app.py`, `requirements.txt`، إلخ.
4. انتظر حتى تكتمل جميع الملفات، وعددها 33 ملفاً. أكبرها `combined_rf_wat.joblib` (16.7 MB) وقد يأخذ وقتاً أطول.
5. أسفل الصفحة اضغط **Commit changes**.

### تحقق بعد الرفع

يجب أن تظهر في الصفحة الرئيسية للمستودع العناصر التالية:

```
.streamlit/
data/
tests/
vtm/
.gitignore
DEPLOY_STEPS_AR.md
README.md
pytest.ini
requirements-dev.txt
requirements.txt
streamlit_app.py
```

- ادخل إلى `data/exports` وتأكد أن فيه **9 ملفات**.
- ادخل إلى `vtm/assets` وتأكد أن فيه `theme.css` و`pulse.js`.
- **إذا لم يظهر المجلد `.streamlit`:**
  1. اضغط **Add file** ثم **Create new file**.
  2. اكتب في خانة الاسم: `.streamlit/config.toml`
  3. افتح الملف `vtm_deploy\.streamlit\config.toml` بالمفكرة (Notepad)، وانسخ محتواه والصقه.
  4. اضغط **Commit changes**.

## الجزء 4: النشر على Streamlit Community Cloud

1. افتح https://share.streamlit.io
2. اضغط **Continue with GitHub** ووافق على ربط حسابك.
3. اضغط **Create app**، ثم اختر **Deploy a public app from GitHub**.
4. املأ الخانات:
   - **Repository:** اسمك/volve-production-lab
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
   - **App URL:** اختر اسماً قصيراً للرابط، مثلاً `volve-production-lab`
5. اضغط **Advanced settings**، واختر **Python version: 3.12**، ثم **Save**.
   هذه الخطوة مهمة لأن إصدارات المكتبات مثبّتة على Python 3.12.
6. اضغط **Deploy**.
7. انتظر من 3 إلى 6 دقائق، وستظهر سجلات التثبيت على الجانب. عند الانتهاء يفتح التطبيق على رابط مثل:
   `https://volve-production-lab.streamlit.app`

## الجزء 5: التحقق من أن كل شيء يعمل

- [ ] شريط أعلى الصفحة يقول "Export package: 8 of 8 files match their SHA-256".
- [ ] تغيير البئر يعمل، ويظهر الضوء الماسح على الرسم.
- [ ] الضغط على يوم في فترة الاختبار يفتح ذلك اليوم في Production Pulse.
- [ ] تبويب Model Senses: تحريك شريط ساعات التشغيل يغيّر التقدير ويُظهر التحذيرات.

## مشاكل محتملة وحلولها

| المشكلة | الحل |
|---|---|
| فشل التثبيت مع رسالة عن `numpy` أو `scikit-learn` | تأكد أن إصدار Python هو 3.12: من القائمة ⋮ بجانب التطبيق اختر Settings، ثم General، ثم Python version. بعدها اضغط Reboot app. |
| `FileNotFoundError` لملفات `data/exports` | بعض الملفات لم تُرفع. ارجع للجزء 3 وارفع الملف الناقص في نفس المسار. |
| الألوان فاتحة أو الشكل غير داكن | المجلد `.streamlit` لم يُرفع. أنشئه كما في الجزء 3. |
| التطبيق "نائم" (Zzz) | التطبيق المجاني ينام بعد أيام بدون زيارات. اضغط "Yes, get this app back up" وانتظر دقيقة. **افتحه قبل العرض بدقائق.** |

## تعديل التطبيق لاحقاً

عدّل الملف من GitHub مباشرة (افتح الملف ثم اضغط أيقونة القلم ✏️، ثم Commit changes)، أو ارفع النسخة الجديدة بنفس الاسم. Streamlit يعيد التشغيل تلقائياً خلال دقيقة.
