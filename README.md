# Система моніторингу якості повітря України

**🌐 Дашборд онлайн:** [app2python.onrender.com](https://app2python.onrender.com)

Інтерактивний дашборд для відстеження якості повітря в 20 містах України
з ML-прогнозуванням на основі Facebook Prophet.

Кваліфікаційна робота на тему
«Розробка інформаційної системи моніторингу якості повітря».

## Можливості

- **5 вкладок:** Огляд, Деталі, Історія, Прогноз, Карта
- **20 міст України** з вибором через список або інтерактивну карту
- **7 районів Кривого Рогу** з окремими маркерами на мапі
- **2 джерела даних:** OpenWeatherMap Air Pollution API + WAQI (aqicn.org)
- **SQLite-кеш** на 30 днів (оновлення щогодини)
- **ML-прогнозування** на 48 годин (Prophet) із порівнянням точності (MAE)
- **Інтерактивна карта** на базі OpenStreetMap (безкоштовно, без токену)
- **Випадковий український анекдот** у футері

## Отримання API-ключів

### 1. OpenWeatherMap

1. Зареєструватися на https://openweathermap.org
2. Перейти в розділ «API keys»: https://home.openweathermap.org/api_keys
3. Створити ключ (безкоштовно)
4. **Увага:** новий ключ активується протягом 2 годин
5. Безкоштовний ліміт: 1000 викликів/день
6. Ендпоінт: `api.openweathermap.org/data/2.5/air_pollution`

### 2. WAQI (World Air Quality Index)

1. Зареєструватися на https://aqicn.org/data-platform/token/
2. Підтвердити email — токен надійде на пошту
3. Безкоштовний ліміт: 1000 викликів/хвилину
4. Ендпоінт: `api.waqi.info/feed/{city}/`

## Локальний запуск

### Встановлення

```bash
pip install -r requirements.txt
```

### Запуск

```bash
export OWM_API_KEY="ваш_ключ_openweathermap"
export WAQI_API_KEY="ваш_токен_waqi"

python app.py
```

Відкрити в браузері: **http://localhost:8050**

## Розгортання на Render.com

### Крок 1: Створити репозиторій на GitHub

```bash
git init
git add app.py engine.py requirements.txt anekdoty_uk.jsonl README.md
git commit -m "feat: air quality monitoring dashboard"
git remote add origin <url-вашого-репозиторію>
git push -u origin main
```

### Крок 2: Створити Web Service на Render

1. Зайти на https://dashboard.render.com
2. Натиснути **New +** → **Web Service**
3. Підключити GitHub-репозиторій
4. Налаштувати:

| Параметр | Значення |
|---|---|
| **Runtime** | Python 3 |
| **Build Command** | `pip install -r requirements.txt` |
| **Start Command** | `python app.py` |
| **Plan** | Free |

5. Додати **Environment Variables**:

| Key | Value |
|---|---|
| `OWM_API_KEY` | ваш ключ OpenWeatherMap |
| `WAQI_API_KEY` | ваш токен WAQI |

6. Натиснути **Deploy Web Service**

### Примітки щодо Free Tier

- **750 годин/місяць** безкоштовно
- Дашборд **засинає** після 15 хвилин без запитів
- При наступному запиті **прокидається** (може зайняти ~30 секунд)
- SQLite-база зберігається між перезапусками (ephemeral disk)

## Структура проєкту

```
├── app.py              # Dash UI: макет, callback-функції, графіки, карта
├── engine.py           # Бізнес-логіка: API-клієнти, SQLite-кеш, Prophet ML, анекдоти
├── anekdoty_uk.jsonl   # Українські анекдоти (один JSON-об'єкт на рядок)
├── requirements.txt    # Залежності Python
└── README.md           # Цей файл
```

## Технічний стек

| Компонент | Технологія |
|---|---|
| Фреймворк | Dash 4.x + Plotly |
| Стилізація | Bootstrap (dash-bootstrap-components) |
| Дані | pandas DataFrame |
| API | requests |
| Кеш | SQLite (stdlib) |
| ML | Facebook Prophet |
| Карта | Plotly Scattermapbox + OpenStreetMap |
| Деплой | Render.com Web Service |

## Показники якості повітря

| Показник | Джерело | Одиниці |
|---|---|---|
| PM2.5 | OWM + WAQI | мкг/м³ |
| PM10 | OWM + WAQI | мкг/м³ |
| NO₂ | OWM | мкг/м³ |
| SO₂ | OWM | мкг/м³ |
| O₃ | OWM | мкг/м³ |
| CO | OWM | мкг/м³ |
| NH₃ | OWM | мкг/м³ |
| AQI | OWM (1-5) + WAQI (0-500) | індекс |
| Температура | WAQI | °C |
| Вологість | WAQI | % |
