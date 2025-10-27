from deepface import DeepFace
from retinaface import RetinaFace
from PIL import Image, ImageDraw, ImageFont
import os

class EmotionCamNeiro():
    def __init__(self):
        self.path_folder = 'neiro_and_camera/test_photos'
        self.path_new_photos = 'neiro_and_camera/new_photos'
        self.paths_to_images = []
        self.images_names = []
        self.image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp'}
        
    def get_images_from_folder(self):
        for image in os.listdir(self.path_folder):
            text, ext = os.path.splitext(image)
            if ext.lower() in self.image_extensions:
                full_path = os.path.join(self.path_folder, image)
                self.images_names.append(text)
                self.paths_to_images.append(full_path)
    
    def detect_emotion(self):
        counter = 0
        if not os.path.exists(self.path_new_photos):
            os.makedirs(self.path_new_photos)
            print('Создана папка new_photos для сохранения новых изображений')
                    
        for path in self.paths_to_images:
            image = Image.open(path).convert("RGB")
            draw = ImageDraw.Draw(image)
            
            faces = RetinaFace.detect_faces(path)
            if not faces:
                print('Лицо не обнаружено')
            else:
                try:
                    analyzer = DeepFace.analyze(path, actions=['emotion'], detector_backend='retinaface', enforce_detection=False)
                    emotions_list = analyzer if isinstance(analyzer, list) else [analyzer]
                except Exception as e:
                    print("Ошибка анализа эмоций:", e)
                    emotions_list = [None] * len(faces)
                    
            for i, (key, face_data) in enumerate(faces.items()):
                facial_area = face_data["facial_area"]
                x1, y1, x2, y2 = facial_area

                emotion_label = "unknown"
                if i < len(emotions_list) and emotions_list[i] is not None:
                    emotion_label = emotions_list[0]['dominant_emotion']

                draw.rectangle([x1, y1, x2, y2], outline="red", width=7)
                font = ImageFont.truetype("arial.ttf", size=24)

                draw.text((x1, y1 - 25), emotion_label, fill="red", font=font)

            save_images_path = f'neiro_and_camera/new_photos/{self.images_names[counter]}.png'
            image.save(save_images_path)
            print(f"Результат сохранён: {save_images_path}")
            counter += 1
            
    def start_emotion_detect(self):
        self.get_images_from_folder()
        self.detect_emotion()
    
if __name__ == '__main__':
    neiro_face_emotions = EmotionCamNeiro()
    neiro_face_emotions.start_emotion_detect()