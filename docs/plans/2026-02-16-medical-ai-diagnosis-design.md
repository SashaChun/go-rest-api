# Medical AI Diagnosis System - Design Document

**Date:** 2026-02-16
**Author:** AI Assistant
**Status:** Approved

## Overview

AI система для визначення хвороб за симптомами з використанням глибокого навчання. Система буде тренувати власну нейронну мережу на синтетичних даних, підтримувати інкрементальне навчання та надавати CLI інтерфейс для діагностики.

## Requirements Summary

- **Language:** Python
- **ML Approach:** Deep Learning з нуля (TensorFlow/Keras)
- **Dataset:** Синтетично згенерований (100+ хвороб, 200+ симптомів)
- **Interface:** Command-line (CLI)
- **Scale:** Велика система (100+ diseases, 200+ symptoms)
- **Output:** Топ-1 найкращий діагноз + топ-5 альтернатив з ймовірностями
- **Features:** Метрики якості, візуалізація, збереження моделі, інкрементальне навчання, логування

## Technology Stack

**Core:**
- Python 3.8+
- TensorFlow 2.x / Keras
- NumPy, Pandas

**Visualization:**
- Matplotlib
- Seaborn
- Scikit-learn (metrics utilities)

**Other:**
- argparse (CLI)
- logging (structured logging)
- json (metadata storage)

## Architecture

### System Components

Система складається з 5 основних модулів:

#### 1. Data Generator (`src/data_generator.py`)
- Генерує синтетичний датасет з хворобами та симптомами
- Використовує правила + статистичні розподіли для реалістичності
- Створює 100+ хвороб, 200+ симптомів з різними кореляціями
- Експортує у форматі CSV/JSON

**Key class:** `SyntheticDataGenerator`
- `generate_diseases()`: створює список хвороб
- `generate_symptoms()`: створює список симптомів
- `create_disease_symptom_rules()`: визначає кореляції (хвороба → симптоми)
- `generate_samples()`: генерує 10,000-50,000 тренувальних прикладів

#### 2. Model Architecture (`src/model.py`)
- Keras Sequential model з наступною структурою:
  - Input layer: binary vector розміром 200+ (один нейрон на симптом)
  - Hidden layer 1: Dense(512, activation='relu') + Dropout(0.3)
  - Hidden layer 2: Dense(256, activation='relu') + Dropout(0.3)
  - Hidden layer 3: Dense(128, activation='relu') + Dropout(0.2)
  - Output layer: Dense(100+, activation='softmax')
- Компіляція: Adam optimizer, categorical cross-entropy loss

**Key class:** `DiagnosisModel`
- `build_model()`: конструює нейронну мережу
- `compile_model()`: налаштовує optimizer та loss
- `get_model_summary()`: повертає інформацію про архітектуру

#### 3. Training Pipeline (`src/train.py`)
- Завантаження та препроцесинг даних (train/validation/test split 70/15/15%)
- Тренування з callbacks: EarlyStopping, ModelCheckpoint, TensorBoard
- Збереження метрик: accuracy, precision, recall, F1-score
- Візуалізація: графіки loss/accuracy, confusion matrix
- Збереження моделі у `.h5` і metadata у `.json`

**Key class:** `ModelTrainer`
- `prepare_data()`: split та preprocessing
- `train()`: training loop з callbacks (50-100 epochs, batch size 32-64)
- `evaluate()`: розраховує метрики на test set
- `visualize_results()`: створює графіки

#### 4. Prediction Engine (`src/predict.py`)
- Завантаження збереженої моделі
- Інтерфейс для предикції: симптоми → топ-N хвороб з ймовірностями
- Підтримка інкрементального навчання: дотренування на нових даних

**Key class:** `DiagnosisPredictor`
- `load_model()`: завантажує модель та метадані
- `predict()`: конвертує симптоми → binary vector → predictions
- `retrain()`: інкрементальне навчання з нових даних

#### 5. CLI Interface (`src/cli.py`)
- Головний entry point
- Команди: `train`, `predict`, `retrain`, `evaluate`, `info`
- Інтерактивний режим для введення симптомів
- Pretty-printing результатів

**Key functions:**
- `main()`: entry point з argparse
- `interactive_mode()`: діалог з користувачем
- `batch_mode()`: предикція з файлу

### Directory Structure

```
medical-ai-diagnosis/
├── src/
│   ├── __init__.py
│   ├── data_generator.py      # Synthetic data generation
│   ├── model.py                # Neural network architecture
│   ├── train.py                # Training pipeline
│   ├── predict.py              # Prediction engine
│   └── cli.py                  # CLI interface
├── data/
│   ├── synthetic_dataset.csv   # Generated training data
│   └── symptoms_diseases_mapping.json  # Metadata
├── models/
│   ├── trained_model.h5        # Saved model weights
│   └── model_metadata.json     # Model info (symptoms, diseases)
├── logs/
│   ├── training.log            # Training events
│   ├── prediction.log          # Prediction history
│   └── errors.log              # Errors only
├── visualizations/
│   ├── training_curves.png     # Loss/accuracy plots
│   ├── confusion_matrix.png    # Confusion matrix heatmap
│   └── per_class_metrics.png   # Per-disease metrics
├── docs/
│   └── plans/
│       └── 2026-02-16-medical-ai-diagnosis-design.md
├── requirements.txt
├── README.md
└── .gitignore
```

## Data Flow

### Phase 1: Data Generation
```
SyntheticDataGenerator
  ↓
1. Створює списки хвороб (100+) та симптомів (200+)
  ↓
2. Визначає правила кореляцій (disease → symptoms mapping)
   - Кожна хвороба має 5-15 характерних симптомів
   - Симптоми мають ймовірності (грип → температура 95%, кашель 80%)
  ↓
3. Генерує N прикладів (10,000-50,000)
  ↓
4. Додає шум та варіативність (не всі симптоми завжди присутні)
  ↓
5. Зберігає у data/synthetic_dataset.csv
   Format: [symptom_1, symptom_2, ..., symptom_200, disease_label]
```

### Phase 2: Training
```
ModelTrainer.prepare_data()
  ↓
Завантажує CSV → Pandas DataFrame
  ↓
X = symptom columns (binary vectors)
y = disease labels → one-hot encoding
  ↓
Train/Val/Test split (70/15/15%)
  ↓
ModelTrainer.train()
  ↓
Ітерації по epochs (50-100):
  - Forward pass (batch → predictions)
  - Calculate loss (categorical cross-entropy)
  - Backward pass (gradient descent via Adam)
  - Update weights
  ↓
Callbacks:
  - EarlyStopping (patience=10)
  - ModelCheckpoint (save best model)
  - TensorBoard (optional logging)
  ↓
Збереження:
  - models/trained_model.h5 (weights + architecture)
  - models/model_metadata.json (symptom/disease mappings, metrics)
```

### Phase 3: Prediction (CLI)
```
User: python cli.py predict
  ↓
CLI показує список симптомів (numbered 0-200+)
  ↓
User вибирає індекси: 1, 5, 23, 45, 78
  ↓
DiagnosisPredictor.predict()
  ↓
1. Конвертує індекси → binary vector [0,1,0,0,0,1,...]
  ↓
2. model.predict(vector) → probability distribution [0.05, 0.32, 0.01, ...]
  ↓
3. Сортує за ймовірністю, бере топ-5
  ↓
4. Повертає:
   {
     "top_prediction": {"disease": "Грип", "probability": 0.87},
     "alternatives": [
       {"disease": "Застуда", "probability": 0.06},
       {"disease": "Бронхіт", "probability": 0.03},
       ...
     ]
   }
  ↓
CLI форматує та виводить результат з кольорами
```

### Phase 4: Incremental Learning
```
User: python cli.py retrain --new-data new_samples.csv
  ↓
DiagnosisPredictor.retrain()
  ↓
1. Завантажує існуючу модель
  ↓
2. Завантажує нові дані (має бути той самий формат)
  ↓
3. Компілює з lower learning rate (0.0001 замість 0.001)
  ↓
4. Тренує 10-20 epochs на нових даних
  ↓
5. Зберігає оновлену модель (може створити версію v2, v3...)
  ↓
6. Логує: "Model retrained with X new samples"
```

## Error Handling

### Level 1: Input Validation

**CLI validation:**
- Перевірка індексів симптомів (0 ≤ index < num_symptoms)
- Мінімум 1 симптом має бути обраний
- Перевірка існування файлів моделі перед predict
- Валідація формату CSV для retrain

**Examples:**
```python
if not symptoms_indices:
    logger.error("No symptoms selected")
    raise ValueError("Please select at least one symptom")

if max(symptoms_indices) >= len(all_symptoms):
    logger.error(f"Invalid symptom index: {max(symptoms_indices)}")
    raise IndexError(f"Symptom index out of range (max: {len(all_symptoms)-1})")
```

### Level 2: Model Error Handling

**Training errors:**
- Недостатньо даних (< 5000 samples) → чітке повідомлення
- NaN/Inf у даних → warning та очистка
- Out of memory → рекомендація зменшити batch size
- Модель не конвергує → early warning якщо loss не зменшується

**Prediction errors:**
- Модель не знайдена → "Run 'python cli.py train' first"
- Mismatch input size → перевірка кількості симптомів
- Низька впевненість (max prob < 10%) → "Uncertain diagnosis, consider more symptoms"

### Level 3: Logging Strategy

**Log levels:**
- **INFO**: нормальні операції (model loaded, training started)
- **WARNING**: підозрілі ситуації (low accuracy, long training)
- **ERROR**: помилки що можна виправити (invalid input)
- **CRITICAL**: фатальні помилки (corrupted model file)

**Log format:**
```
2026-02-16 15:30:45 - INFO - Loading model from models/trained_model.h5
2026-02-16 15:30:46 - INFO - Model loaded: 100 diseases, 200 symptoms
2026-02-16 15:31:10 - WARNING - Low confidence: max probability 0.23
2026-02-16 15:32:00 - ERROR - Invalid symptom index: 250 (max: 200)
```

**Log files:**
- `logs/training.log` - всі події тренування
- `logs/prediction.log` - історія предикцій
- `logs/errors.log` - тільки помилки (ERROR, CRITICAL)

### Level 4: Graceful Degradation

**Fallback strategies:**
- Модель пошкоджена → пропозиція retrain
- Visualization fails → продовжити без графіків (warning)
- TensorBoard unavailable → логувати тільки у файл

**User-friendly messages:**
```
❌ Error: Model file not found
✓ Solution: Run 'python cli.py train' to train a new model

❌ Error: Insufficient training data (500 samples)
✓ Solution: Generate at least 5000 samples for reliable training
```

## Visualization & Metrics

### Training Metrics

**During training (per epoch):**
- Loss (train and validation): categorical cross-entropy
- Accuracy (train and validation): % correct predictions
- Збереження у Keras history object

**After training (on test set):**
- **Accuracy**: загальна точність
- **Precision**: точність для кожного класу
- **Recall**: повнота для кожного класу
- **F1-score**: гармонічне середнє precision/recall
- **Top-5 Accuracy**: чи правильна хвороба у топ-5 предикцій
- **Confusion Matrix**: 100x100 матриця помилок

**Example evaluation report:**
```
=== Model Evaluation Report ===
Overall Accuracy: 87.5%
Macro-avg Precision: 85.3%
Macro-avg Recall: 84.8%
Macro-avg F1-score: 85.0%
Top-5 Accuracy: 95.2%

Most confused disease pairs:
  Грип ↔ Застуда (12% confusion)
  Мігрень ↔ Головний біль напруги (8% confusion)
```

### Visualizations

**1. Training Curves** (`visualizations/training_curves.png`):
- Loss (train vs validation) over epochs
- Accuracy (train vs validation) over epochs
- Допомагає виявити overfitting/underfitting

**2. Confusion Matrix** (`visualizations/confusion_matrix.png`):
- Heatmap показує які хвороби модель плутає
- Може бути великий (100x100), можна зробити топ-20 diseases

**3. Prediction Confidence Distribution**:
- Histogram ймовірностей на test set
- Показує як впевнена модель

**4. Per-Class Metrics** (`visualizations/per_class_metrics.png`):
- Bar chart precision/recall/f1 для кожної хвороби
- Допомагає знайти проблемні класи

**Tools:**
- Matplotlib: основні графіки
- Seaborn: confusion matrix heatmaps
- Scikit-learn: classification_report, confusion_matrix utilities

## CLI Commands

### train
Тренує нову модель з нуля
```bash
python cli.py train [--samples N] [--epochs E] [--batch-size B]
```

### predict
Інтерактивний режим предикції
```bash
python cli.py predict [--model-path PATH]
```

### retrain
Інкрементальне навчання з нових даних
```bash
python cli.py retrain --new-data PATH [--epochs E]
```

### evaluate
Оцінює модель на тестовому сеті
```bash
python cli.py evaluate [--visualize]
```

### info
Показує інформацію про модель
```bash
python cli.py info
```

## Success Criteria

**Functional:**
- ✅ Система генерує синтетичний датасет з 100+ хвороб, 200+ симптомів
- ✅ Модель тренується та досягає > 80% accuracy на test set
- ✅ CLI дозволяє вводити симптоми та отримувати топ-5 діагнозів
- ✅ Модель зберігається та завантажується коректно
- ✅ Інкрементальне навчання працює без втрати якості

**Non-functional:**
- ✅ Тренування займає < 30 хвилин на CPU
- ✅ Предикція виконується < 1 секунди
- ✅ Код модульний та легко розширюваний
- ✅ Логування покриває всі критичні операції
- ✅ Візуалізації інформативні та зрозумілі

## Future Enhancements (Out of Scope)

- Веб-інтерфейс (Flask/FastAPI)
- Реальні медичні датасети (замість синтетичних)
- Multi-label classification (кілька хвороб одночасно)
- Пояснення рішень (explainability)
- API для інтеграції з іншими системами
- Підтримка нечітких симптомів (mild/severe)
- Мобільний застосунок

## Risks & Mitigations

**Risk 1:** Синтетичні дані не реалістичні
- **Mitigation:** Використати медичну експертизу для правил кореляцій, додати варіативність

**Risk 2:** Overfitting на синтетичних даних
- **Mitigation:** Dropout layers, early stopping, достатньо великий датасет

**Risk 3:** Низька accuracy через багато класів (100+)
- **Mitigation:** Збалансований датасет, достатня кількість hidden neurons, топ-5 accuracy як метрика

**Risk 4:** Складність інкрементального навчання
- **Mitigation:** Почати з простого підходу (retrain з lower LR), додати складніше пізніше

## Approved Approach

**Primary:** TensorFlow/Keras Sequential model
- Найкращий баланс простоти та потужності
- Ідеальний для масштабу проєкту (100+ класів)
- Чудова підтримка метрик, візуалізації, збереження
- Інкрементальне навчання works out-of-the-box

## Next Steps

1. Create implementation plan (invoke writing-plans skill)
2. Set up project structure and dependencies
3. Implement data generator
4. Implement model architecture
5. Implement training pipeline
6. Implement prediction engine
7. Implement CLI interface
8. Test and validate
9. Document usage
