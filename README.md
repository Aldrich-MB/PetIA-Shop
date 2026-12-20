# 🐾 PetIA Shop — Dashboard Web Inteligente de Mascotas

> Aprendizaje Automático · Unidad III
> Ingeniería en Sistemas Computacionales · TESJo

Aplicación web dinámica desarrollada con Flask que administra un dataset
original de 500,000 mascotas (perro, gato, ave y tortuga). El sistema
integra técnicas de aprendizaje supervisado (clasificación) y no
supervisado (agrupamiento y asociación), permitiendo la interacción en
tiempo real a través de un dashboard.

------------------------------------------------------------------------

## 📑 Tabla de Contenidos

1. Tecnologías Utilizadas
2. Estructura del Proyecto
3. Características Implementadas
4. Instalación y Ejecución
5. Equipo de Desarrollo

------------------------------------------------------------------------

## 🛠 Tecnologías Utilizadas

| Capa                 | Tecnologías                                      |
|----------------------|--------------------------------------------------|
| Backend              | Python 3, Flask, Pandas, Scikit-Learn, Joblib    |
| Frontend             | HTML5, CSS3, JavaScript (Vanilla), Chart.js      |
| Control de Versiones | Git y GitHub                                     |

------------------------------------------------------------------------

## 📂 Estructura del Proyecto

PetIA-Shop/
│
├── app.py                       # Servidor Flask, rutas de API y lógica de ML
├── requirements.txt             # Dependencias del proyecto
├── README.md                    # Documentación general
├── .gitignore                   # Archivos ignorados por Git
│
├── dataset/                     # Datos originales
│   ├── mascotas.csv             # Dataset original de 500,000 registros
│   └── generar_dataset.py       # Script generador de datos
│
├── models/                      # Modelos entrenados y transformadores (.pkl)
│
├── modulos/                     # Lógica de validación (Integrante 1)
│   ├── __init__.py
│   ├── datos.py                 # Gestor del dataset en memoria
│   ├── esquema.py               # Definición de columnas, rangos y razas
│   └── validacion.py            # Validaciones de CSV y formularios
│
├── static/                      # Recursos estáticos del frontend
│   ├── css/                     # Hojas de estilo (I1)
│   ├── js/                      # Lógica del cliente y gráficas (I1)
│   ├── img/                     # Imágenes de las razas
│   └── vendor/                  # Librerías de terceros (Chart.js, Iconos)
│
└── templates/                   # Plantillas HTML
    └── index.html               # Dashboard de una sola página (I1)

------------------------------------------------------------------------

## ✨ Características Implementadas

### 📊 Administración del Dataset (I1)
- Carga y validación del CSV
- Contador dinámico de registros
- Tabla paginada con filtros
- Gráficas exploratorias

### 🧠 Entrenamiento (I2)
- División estricta de datos (75% train · 15% validación · 10% test)
  sin fugas de información
- Comparación automática de tres clasificadores:
  - GaussianNB
  - Árbol de Decisión
  - Random Forest

### 🔍 Clasificación (I2)
- Formulario con las 5 características (peso, altura, edad, actividad, pelaje)
- Predicción del tipo de mascota
- Probabilidades por cada clase

### 📈 Métricas de Evaluación (I2)
- Error total (1 - accuracy)
- FPR macro
- FNR macro
- F1-score
- Matriz de confusión (sobre el conjunto de prueba)

### 🧩 Agrupamiento K-means (I3)
- Módulo preparado para descubrir perfiles semejantes sin usar etiquetas

### 🔗 Asociación Apriori (I3)
- Módulo preparado para descubrir reglas entre características con
  soporte, confianza y lift

------------------------------------------------------------------------

## 🚀 Instalación y Ejecución

### 1️⃣ Clonar el repositorio

git clone https://github.com/TU_USUARIO/PetIA-Shop.git
cd PetIA-Shop

### 2️⃣ Crear y activar un entorno virtual

python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

### 3️⃣ Instalar las dependencias

pip install -r requirements.txt

### 4️⃣ Ejecutar la aplicación

python app.py

### 5️⃣ Abrir en el navegador

Visita http://127.0.0.1:5000 para ver el dashboard en funcionamiento.

------------------------------------------------------------------------

## 👥 Equipo de Desarrollo

| Integrante   | Rol                                                                 |
|--------------|---------------------------------------------------------------------|
| Integrante 1 | Diseño UI/UX, estructura del frontend, administración del dataset y módulos de validación |
| Integrante 2 | Backend, integración de Flask, entrenamiento de clasificadores y predicciones |
| Integrante 3 | Implementación de K-means, Apriori y generación de gráficas analíticas |
| Integrante 4 | Documentación técnica, pruebas de calidad (QA) y demostración final |

------------------------------------------------------------------------

TESJo · Ingeniería en Sistemas Computacionales · Aprendizaje Automático — Unidad III