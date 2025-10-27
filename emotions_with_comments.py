from deepface import DeepFace # импрот библиотеки для распознавания эмоции
from retinaface import RetinaFace # импорт библиотеки для детекта лица на фото
from PIL import Image, ImageDraw, ImageFont # импорт библиотеки для работы с фотографиями
import os # импорт библиотеки для загрузки изображений из папки

class EmotionCamNeiro(): # создаём класс для программы
    def __init__(self): # инициализируем переменные
        self.path_folder = 'neiro_and_camera/test_photos' # путь к папке с фотографиями
        self.path_new_photos = 'neiro_and_camera/new_photos' # путь к папке с новыми фотографиями
        self.paths_to_images = [] # список для хранения путей к изображениям
        self.images_names = [] # список для хранения названий файлов
        self.image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'} # расширения для изображений
        
    def get_images_from_folder(self): # функция для загрузки всех изображений
        for image in os.listdir(self.path_folder): # проходимся по всем файлам в папке
            text, ext = os.path.splitext(image) # разделяем путь на название файла и его расширение
            if ext.lower() in self.image_extensions: # проверяем есть ли расширение этого файла в списке нужных расширений
                full_path = os.path.join(self.path_folder, image) # создаём полный путь к файлу
                self.images_names.append(text) # сохраняем название изображения
                self.paths_to_images.append(full_path) # добавляем его в список со всеми изображениями
    
    def detect_emotion(self): # функция для обработки и сохранения новых изображений
        counter = 0 # счётчик для индексов в images_names
        if not os.path.exists(self.path_new_photos): # проверяем наличие папки для сохранения изображений
            os.makedirs(self.path_new_photos) # если папки нет, то создаём её
            print('Создана папка new_photos для сохранения новых изображений') # оповещае о создании папки пользователя
        
        for path in self.paths_to_images: # проходимся по всем сохранённым путям в списке
            image = Image.open(path).convert("RGB") # загружаем изображение и конвертируем его в RBG цвета
            draw = ImageDraw.Draw(image) # создаём объект рисования (то есть будем рисовать на изображении image)
            
            faces = RetinaFace.detect_faces(path) # обнаруживаем лица на изображении
            if not faces: # проверяем наличие лиц на изображении
                print('Лицо не обнаружено') # если нет лица, то выводим лицо не обнаружено
            else:
                try:
                    analyzer = DeepFace.analyze(path, actions=['emotion'], detector_backend='retinaface', enforce_detection=False) # создаём анализатор для распознавания эмоций на изображении
                    # actions - это то, что будет анализатор находить на изображении. В нашем случае это эмоция - 'emotion' (также можно возраст - 'age', пол - 'gender', расовая принадлежность - 'race')
                    # detector_backend - это декторы лиц, которые будет использовать анализатор, у нас retinaface (ещё есть 'opencv', 'ssd', 'dlib', 'mtcnn', 'yolov8', 'yunet')
                    # enforce_detection - при True - если не находит лицо, то возвращается ошибка, если False - то просто возвращает пустой список []
                    emotions_list = analyzer if isinstance(analyzer, list) else [analyzer] # превращаем результат анализатора в список 
                except Exception as e: 
                    print("Ошибка анализа эмоций:", e) # если обнаружена ошибка, то выводим ошибку анализа эмоций
                    emotions_list = [None] * len(faces) # умножаем количество лиц на None чтобы не получить ошибку при переборе их в списке
                    
            for i, (key, face_data) in enumerate(faces.items()): # перебираем словарь и получаем сразу индекс, ключ к лицу и информацию о лице
                facial_area = face_data["facial_area"] # извлекает из словаря координаты лица для обводки лица в квадрат
                x1, y1, x2, y2 = facial_area # распределяем 4 координаты крайних точек лица по 4 переменным 

                emotion_label = "unknown" # задаём неизвестную эмоцию
                if i < len(emotions_list) and emotions_list[i] is not None: # безопасно получаем данные об эмоции
                    emotion_label = emotions_list[0]['dominant_emotion'] # берём доминирующую эмоцию

                draw.rectangle([x1, y1, x2, y2], outline="green", width=7) # рисуем квадрат по координатам точек лица зелёным цветом с шириной кисти 5 пикселей
                font = ImageFont.truetype("arial.ttf", size=24) # загружаем системный шрифт

                draw.text((x1, y1 - 25), emotion_label, fill="green", font=font) # рисуем на изображении зелёный текст системным шрифтом

            save_images_path = f'neiro_and_camera/new_photos/{self.images_names[i]}.png' # путь к сохранённому изображению
            image.save(save_images_path) # сохраняем изображение
            print(f"Результат сохранён: {save_images_path}") # оповещаем о сохранении изображения пользователя
            counter += 1 # прибавляем к счётчику 1
            
    def start_emotion_detect(self): # функция запуска программы
        self.get_images_from_folder() # извлекаем файлы
        self.detect_emotion() # сохраняем изображения с эмоциями
    
if __name__ == '__main__': # запуск скрипта
    neiro_face_emotions = EmotionCamNeiro()
    neiro_face_emotions.start_emotion_detect()