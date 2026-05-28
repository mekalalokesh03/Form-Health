from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
import numpy as np
import cv2
import os
import json
import requests
from PIL import Image
import io
import base64
import pickle
import random
from datetime import datetime
from dotenv import load_dotenv
import logging
import sys
import traceback
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash

# Configure TensorFlow for better performance under constrained server memory
try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.set_soft_device_placement(True)
except:
    pass

# Configure logging to output to both file and console
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('flask_app.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

print("Starting application...")

# Initialize Flask app
app = Flask(__name__)

# Database Configuration (supports PostgreSQL on Render, falls back to SQLite locally)
database_url = os.getenv('DATABASE_URL')
if database_url:
    if database_url.startswith("postgres://"):
        database_url = database_url.replace("postgres://", "postgresql://", 1)
    app.config['SQLALCHEMY_DATABASE_URI'] = database_url
else:
    app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///farm_health.db'

app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Database Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    predictions = db.relationship('Prediction', backref='user', lazy=True, cascade='all, delete-orphan')
    feedback = db.relationship('UserFeedback', backref='user', lazy=True, cascade='all, delete-orphan')
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)
    
    def to_dict(self):
        return {
            'id': self.id,
            'username': self.username,
            'email': self.email,
            'created_at': self.created_at.isoformat()
        }

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    disease_name = db.Column(db.String(200), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    image_path = db.Column(db.String(300), nullable=False)
    weather_data = db.Column(db.JSON, nullable=True)
    advice = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'disease_name': self.disease_name,
            'confidence': self.confidence,
            'image_path': self.image_path,
            'weather_data': self.weather_data,
            'advice': self.advice,
            'created_at': self.created_at.isoformat()
        }

class UserFeedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    disease = db.Column(db.String(200), nullable=False)
    crop_type = db.Column(db.String(100), nullable=False)
    location = db.Column(db.String(200), nullable=True)
    description = db.Column(db.Text, nullable=False)
    remedy = db.Column(db.Text, nullable=True)
    image_path = db.Column(db.String(300), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'disease': self.disease,
            'crop_type': self.crop_type,
            'location': self.location,
            'description': self.description,
            'remedy': self.remedy,
            'image_path': self.image_path,
            'created_at': self.created_at.isoformat()
        }

# Create database tables
with app.app_context():
    db.create_all()
    logger.info("Database tables created successfully")
    print("Database initialized")

# Global model cache
_cached_model = None
_model_load_lock = False

# Configure CORS properly - restrict to specific origins
ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:8000",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:8000",
]

# Read deployed frontend URL from environment variable for Render production support
frontend_url = os.getenv('FRONTEND_URL')
if frontend_url:
    if frontend_url.endswith('/'):
        frontend_url = frontend_url.rstrip('/')
    ALLOWED_ORIGINS.append(frontend_url)
    if not frontend_url.startswith('http://') and not frontend_url.startswith('https://'):
        ALLOWED_ORIGINS.append(f"https://{frontend_url}")
        ALLOWED_ORIGINS.append(f"http://{frontend_url}")

CORS(app, resources={
    r"/api/*": {
        "origins": ALLOWED_ORIGINS,
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"],
        "max_age": 3600,
        "supports_credentials": True
    }
})

# Configure upload folder
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'gif', 'bmp'}

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

print("Flask app and CORS initialized")

# Helper function to validate file
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def validate_image_file(file):
    """Validate uploaded image file"""
    if not file:
        return False, "No file provided"
    
    if file.filename == '':
        return False, "No file selected"
    
    if not allowed_file(file.filename):
        return False, f"File type not allowed. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}"
    
    # Check file size
    file.seek(0, 2)  # Seek to end
    file_size = file.tell()
    file.seek(0)  # Reset to beginning
    
    if file_size > MAX_FILE_SIZE:
        return False, f"File size exceeds {MAX_FILE_SIZE / (1024*1024)}MB limit"
    
    if file_size < 1000:  # At least 1KB
        return False, "File is too small to be a valid image"
    
    return True, "Valid"

# Load environment variables
load_dotenv()
logger.info("Environment variables loaded")

# Get API keys from environment variables
nvidia_api_key = os.getenv('NVIDIA_API_KEY')
WEATHER_API_KEY = os.getenv('WEATHER_API_KEY')

# Log API key status (masked for security)
if nvidia_api_key:
    masked_key = nvidia_api_key[:8] + '...' + nvidia_api_key[-4:]
    logger.info(f"NVIDIA API key loaded: {masked_key}")
    print(f"NVIDIA API key loaded: {masked_key}")
else:
    logger.error("NVIDIA API key not found in environment variables")
    print("NVIDIA API key not found in environment variables")

if not WEATHER_API_KEY:
    print("Warning: WEATHER_API_KEY not found in environment variables")
else:
    print("WEATHER_API_KEY loaded successfully")

# Load class names
class_names = [
    'Apple__Apple_scab', 'Apple_Black_rot', 'Apple_Cedar_apple_rust', 'Apple__healthy',
    'Blueberry__healthy', 'Cherry(including_sour)_Powdery_mildew',
    'Cherry_(including_sour)healthy', 'Corn(maize)_Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)Common_rust', 'Corn_(maize)Northern_Leaf_Blight', 'Corn(maize)_healthy',
    'Grape__Black_rot', 'Grape_Esca(Black_Measles)', 'Grape__Leaf_blight(Isariopsis_Leaf_Spot)',
    'Grape__healthy', 'Orange_Haunglongbing(Citrus_greening)', 'Peach___Bacterial_spot',
    'Peach__healthy', 'Pepper,_bell_Bacterial_spot', 'Pepper,_bell__healthy',
    'Potato__Early_blight', 'Potato_Late_blight', 'Potato__healthy',
    'Raspberry__healthy', 'Soybean_healthy', 'Squash__Powdery_mildew',
    'Strawberry__Leaf_scorch', 'Strawberry_healthy', 'Tomato__Bacterial_spot',
    'Tomato__Early_blight', 'Tomato_Late_blight', 'Tomato__Leaf_Mold',
    'Tomato__Septoria_leaf_spot', 'Tomato__Spider_mites Two-spotted_spider_mite',
    'Tomato__Target_Spot', 'Tomato_Tomato_Yellow_Leaf_Curl_Virus', 'Tomato_Tomato_mosaic_virus',
    'Tomato_healthy'
]
print(f"Class names loaded: {len(class_names)} classes")

# Function to preprocess image
def preprocess_image(image):
    try:
        # Log input image details
        logger.info(f"Input image shape: {image.shape}, dtype: {image.dtype}")
        
        # Convert to RGB if needed
        if len(image.shape) == 2:
            logger.info("Converting grayscale to RGB")
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            logger.info("Converting RGBA to RGB")
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        elif image.shape[2] == 3:
            # Check if it's BGR (OpenCV default) and convert to RGB
            logger.info("Converting BGR to RGB")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize image to 224x224 (matching model's expected input size)
        logger.info("Resizing image to 224x224")
        image = cv2.resize(image, (224, 224))
        
        # Normalize pixel values
        logger.info("Normalizing pixel values")
        image = image.astype(np.float32) / 255.0
        
        # Add batch dimension
        logger.info("Adding batch dimension")
        image = np.expand_dims(image, axis=0)
        
        # Log final image details
        logger.info(f"Final image shape: {image.shape}, dtype: {image.dtype}, range: [{np.min(image):.3f}, {np.max(image):.3f}]")
        
        return image
        
    except Exception as e:
        logger.error(f"Error in preprocess_image: {str(e)}")
        logger.error(f"Error details: {traceback.format_exc()}")
        raise

# Simulated weather fallback database for popular cities to make it realistic
MOCK_WEATHER_PROFILES = {
    'hyderabad': {"temp": 32.5, "humidity": 55, "wind_speed": 3.8, "description": "Sunny (Simulated)"},
    'mumbai': {"temp": 30.2, "humidity": 80, "wind_speed": 4.5, "description": "Humid and Partly Cloudy (Simulated)"},
    'delhi': {"temp": 36.0, "humidity": 40, "wind_speed": 3.2, "description": "Hot and Dry (Simulated)"},
    'bengaluru': {"temp": 26.8, "humidity": 60, "wind_speed": 5.1, "description": "Pleasant and Breeze (Simulated)"},
    'pune': {"temp": 28.5, "humidity": 58, "wind_speed": 4.0, "description": "Partly Cloudy (Simulated)"},
}

# Function to get weather data
def get_weather_data(city):
    cleaned_city = city.strip().lower()
    
    # Check if a valid API key exists
    has_valid_key = WEATHER_API_KEY and WEATHER_API_KEY != 'your_openweather_api_key' and len(WEATHER_API_KEY) > 10
    
    if has_valid_key:
        try:
            logger.info(f"Fetching real weather data for {city}...")
            response = requests.get(
                f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}&units=metric",
                timeout=8
            )
            logger.info(f"Weather API Response Status: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                return {
                    "temp": round(data["main"]["temp"], 1),
                    "humidity": data["main"]["humidity"],
                    "wind_speed": data["wind"]["speed"],
                    "description": data["weather"][0]["description"].capitalize()
                }
            else:
                logger.warning(f"Weather API returned status code {response.status_code}. Using mock fallback.")
        except Exception as e:
            logger.error(f"Error fetching real weather data: {str(e)}. Using mock fallback.")
            
    # Mock Weather fallback
    logger.info(f"Using simulated weather for city: {city}")
    if cleaned_city in MOCK_WEATHER_PROFILES:
        profile = MOCK_WEATHER_PROFILES[cleaned_city]
    else:
        # Generate a deterministic mock profile based on city name character values
        city_hash = sum(ord(c) for c in cleaned_city)
        temp = round(24.0 + (city_hash % 13), 1)  # 24.0 to 36.0 °C
        humidity = 45 + (city_hash % 41)  # 45% to 85%
        wind_speed = round(1.5 + (city_hash % 7) * 0.7, 1)  # 1.5 to 5.7 m/s
        conditions = ["Clear Sky", "Few Clouds", "Scattered Clouds", "Overcast Clouds", "Light Drizzle", "Mist"]
        condition = conditions[city_hash % len(conditions)]
        profile = {
            "temp": temp,
            "humidity": humidity,
            "wind_speed": wind_speed,
            "description": f"{condition} (Simulated)"
        }
        
    return profile

# Local Treatment Advisory & Expert Farming fallback system
TREATMENT_HEADINGS = {
    'English': {
        'title': "Treatment Plan for {disease}",
        'immediate': "1. Immediate Actions:",
        'treatment': "2. Recommended Treatments/Medicines:",
        'preventive': "3. Preventive Measures:",
        'recovery': "4. Expected Recovery Time:",
        'professional': "5. When to Seek Professional Help:",
        'healthy': "Your plant appears to be healthy! Keep up the good work.",
    },
    'हिंदी': {
        'title': "{disease} के लिए उपचार योजना",
        'immediate': "1. तत्काल कार्रवाई:",
        'treatment': "2. अनुशंसित उपचार/दवाएं:",
        'preventive': "3. निवारक उपाय:",
        'recovery': "4. अपेक्षित सुधार का समय:",
        'professional': "5. पेशेवर मदद कब लें:",
        'healthy': "आपका पौधा स्वस्थ लग रहा है! अच्छा काम जारी रखें।",
    },
    'తెలుగు': {
        'title': "{disease} కోసం చికిత్స ప్రణాళిక",
        'immediate': "1. తక్షణ చర్యలు:",
        'treatment': "2. సిఫార్సు చేసిన చికిత్సలు/మందులు:",
        'preventive': "3. నివారణ చర్యలు:",
        'recovery': "4. కోలుకోవడానికి పట్టే సమయం:",
        'professional': "5. నిపుణుల సహాయం ఎప్పుడు పొందాలి:",
        'healthy': "మీ మొక్క ఆరోగ్యంగా ఉంది! ఇలాగే కొనసాగించండి.",
    },
    'मराठी': {
        'title': "{disease} साठी उपचार योजना",
        'immediate': "1. तातडीची पावले:",
        'treatment': "2. शिफारस केलेले उपचार/औषधे:",
        'preventive': "3. प्रतिबंधात्मक उपाय:",
        'recovery': "4. अपेक्षित सुधारणेचा कालावधी:",
        'professional': "5. तज्ञांचा सल्ला कधी घ्यावा:",
        'healthy': "तुमचे रोप निरोगी दिसत आहे! अशीच काळजी घेत राहा.",
    }
}

ADVICE_CATEGORIES = {
    'healthy': {
        'English': {
            'immediate': "No immediate action required. Continue standard plant care.",
            'treatment': "No medicines needed. Keep the soil moisture and nutrients balanced.",
            'preventive': "Ensure proper spacing, adequate sunlight, and weed control.",
            'recovery': "N/A (Plant is in optimal health)",
            'professional': "Consult an expert if you notice leaf spot, yellowing, or wilting in the future."
        },
        'हिंदी': {
            'immediate': "किसी तत्काल कार्रवाई की आवश्यकता नहीं है। मानक पौधों की देखभाल जारी रखें।",
            'treatment': "किसी दवा की आवश्यकता नहीं है। मिट्टी की नमी और पोषक तत्वों को संतुलित रखें।",
            'preventive': "उचित दूरी, पर्याप्त सूर्य का प्रकाश और खरपतवार नियंत्रण सुनिश्चित करें।",
            'recovery': "लागू नहीं (पौधा इष्टतम स्वास्थ्य में है)",
            'professional': "भविष्य में यदि आप पत्तियों पर धब्बे, पीलापन या मुरझाना देखते हैं तो विशेषज्ञ से सलाह लें।"
        },
        'తెలుగు': {
            'immediate': "తక్షణ చర్యలు అవసరం లేదు. సాధారణ మొక్కల సంరక్షణను కొనసాగించండి.",
            'treatment': "మందులు అవసరం లేదు. నేలలో తేమ మరియు పోషకాలను సమతుల్యంగా ఉంచండి.",
            'preventive': "సరైన దూరం, తగినంత సూర్యరశ్మి మరియు కలుపు నివారణ ఉండేలా చూసుకోండి.",
            'recovery': "వర్తించదు (మొక్క ఉత్తమ ఆరోగ్యంతో ఉంది)",
            'professional': "భవిష్యత్తులో ఆకులపై మచ్చలు, పసుపు రంగులోకి మారడం లేదా వాడిపోవడం గమనిస్తే నిపుణులను సంప్రదించండి."
        },
        'मराठी': {
            'immediate': "कोणत्याही तातडीच्या कृतीची आवश्यकता नाही. नियमित काळजी घ्या.",
            'treatment': "औषधांची गरज नाही. मातीतील ओलावा आणि खते संतुलित ठेवा.",
            'preventive': "रोपांमध्ये योग्य अंतर ठेवा, पुरेसा सूर्यप्रकाश आणि तण नियंत्रण सुनिश्चित करा.",
            'recovery': "लागू नाही (रोप उत्तम आरोग्यात आहे)",
            'professional': "भविष्यात पानांवर ठिपके, पिवळेपणा किंवा कोमेजणे आढळल्यास तज्ञांचा सल्ला घ्या."
        }
    },
    'blight': {
        'English': {
            'immediate': "Prune infected leaves immediately. Burn or bury them away from the field. Do not compost.",
            'treatment': "Spray Copper Hydroxide or Chlorothalonil fungicide. Neem oil can be used for light infections.",
            'preventive': "Practice crop rotation. Avoid overhead watering to keep foliage dry. Mulch the soil.",
            'recovery': "2-3 weeks with proper treatment.",
            'professional': "If blight covers more than 30% of the crop canopy or lesions spread to stems."
        },
        'हिंदी': {
            'immediate': "संक्रमित पत्तियों की तुरंत छंटाई करें। उन्हें खेत से दूर जलाएं या दफनाएं। खाद में न डालें।",
            'treatment': "कॉपर हाइड्रॉक्साइड या क्लोरोथैलोनिल कवकनाशी का छिड़काव करें। हल्के संक्रमण के लिए नीम का तेल इस्तेमाल किया जा सकता है।",
            'preventive': "फसल चक्र अपनाएं। पत्तियों को सूखा रखने के लिए ऊपर से पानी देने से बचें। मिट्टी की मल्चिंग करें।",
            'recovery': "उचित उपचार के साथ 2-3 सप्ताह।",
            'professional': "यदि झुलसा रोग 30% से अधिक पत्तियों को प्रभावित करता है या तने तक फैल जाता है।"
        },
        'తెలుగు': {
            'immediate': "వ్యాధి సోకిన ఆకులను వెంటనే కత్తిరించండి. వాటిని పొలానికి దూరంగా తగలబెట్టండి లేదా పూడ్చండి. కంపొస్ట్‌లో వేయకండి.",
            'treatment': "కాపర్ హైడ్రాక్సైడ్ లేదా క్లోరోథలోనిల్ శిలీంద్ర సంహారిణిని పిచికారీ చేయండి. తేలికపాటి వ్యాప్తికి వేప నూనె వాడవచ్చు.",
            'preventive': "పంట మార్పిడిని పాటించండి. ఆకులు తడవకుండా ఉండటానికి పైనుండి నీరు పోయడం ఆపండి. మల్చింగ్ చేయండి.",
            'recovery': "సరైన చికిత్సతో 2-3 వారాలు.",
            'professional': "బ్లైట్ వ్యాధి 30% కంటే ఎక్కువ పంటకు వ్యాపిస్తే లేదా కాండం మీద మచ్చలు ఏర్పడితే."
        },
        'मराठी': {
            'immediate': "बाधित पाने ताबडतोब छाटून टाका. ती शेतापासून दूर जाळून टाका किंवा जमिनीत गाडून टाका. खतात टाकू नका.",
            'treatment': "कॉपर हायड्रॉक्साइड किंवा क्लोरोथॅलोनिल बुरशीनाशकाची फवारणी करा. कमी संसर्गासाठी कडुनिंबाचे तेल वापरा.",
            'preventive': "पिकांची फेरपालट करा. पाने कोरडी ठेवण्यासाठी वरून पाणी देणे टाळा. आच्छादन करा.",
            'recovery': "योग्य उपचाराने २-३ आठवडे.",
            'professional': "जर करपा रोगाने ३०% हून अधिक पानांचा भाग व्यापला असेल किंवा संसर्ग खोडापर्यंत पसरला असेल."
        }
    },
    'rot': {
        'English': {
            'immediate': "Remove and destroy affected fruits, vines, or branches. Sterilize cutting tools.",
            'treatment': "Apply Mancozeb or Myclobutanil fungicides. Use Trichoderma viride bio-fungicide for organic control.",
            'preventive': "Ensure excellent soil drainage. Prune lower branches to improve ventilation.",
            'recovery': "3-4 weeks depending on dry conditions.",
            'professional': "If rotting is observed at the main stem collar or root zone."
        },
        'हिंदी': {
            'immediate': "प्रभावित फलों, लताओं या शाखाओं को हटाकर नष्ट कर दें। काटने वाले उपकरणों को कीटाणुरहित करें।",
            'treatment': "मैंकोज़ेब या मायक्लोबुटानिल कवकनाशी लगाएं। जैविक नियंत्रण के लिए ट्राइकोडर्मा विरिडी बायो-फंगसाइड का उपयोग करें।",
            'preventive': "उत्कृष्ट मिट्टी जल निकासी सुनिश्चित करें। वेंटिलेशन में सुधार के लिए निचली शाखाओं की छंटाई करें।",
            'recovery': "सूखी परिस्थितियों के आधार पर 3-4 सप्ताह।",
            'professional': "यदि मुख्य तने या जड़ क्षेत्र में सड़न देखी जाती है।"
        },
        'తెలుగు': {
            'immediate': "వ్యాధి సోకిన కాయలు, తీగలు లేదా కొమ్మలను తొలగించి నాశనం చేయండి. కత్తిరించే పరికరాలను శుభ్రపరచండి.",
            'treatment': "మాంకోజెబ్ లేదా మైక్లోబుటానిల్ శిలీంద్ర సంహారిణిని వాడండి. సేంద్రీయ నియంత్రణకు ట్రైకోడెర్మా విరిడి వాడండి.",
            'preventive': "నేలలో నీరు నిల్వ ఉండకుండా చూసుకోండి. గాలి ప్రసరణ కోసం క్రింది కొమ్మలను కత్తిరించండి.",
            'recovery': "వాతావరణ పొడిగా ఉంటే 3-4 వారాలు.",
            'professional': "ముఖ్య కాండం మొదలు వద్ద లేదా వేర్ల వద్ద కుళ్ళు కనిపిస్తే."
        },
        'मराठी': {
            'immediate': "बाधित फळे, वेली किंवा फांद्या काढून नष्ट करा. छाटणीची हत्यारे निर्जंतुक करा.",
            'treatment': "मॅन्कोझेब किंवा मायक्लोबुटानिल बुरशीनाशक वापरा. सेंद्रिय नियंत्रणासाठी ट्रायकोडरमा व्हिरिडी वापरा.",
            'preventive': "पाण्याचा उत्तम निचरा ठेवा. हवा खेळती राहण्यासाठी खालच्या फांद्या छाटा.",
            'recovery': "कोरड्या हवामानाच्या आधारावर ३-४ आठवडे.",
            'professional': "जर मुख्य खोडाजवळ किंवा मुळांच्या भागात सडणे दिसून आले तर."
        }
    },
    'rust': {
        'English': {
            'immediate': "Pick off leaves showing orange/brown pustules. Avoid touching healthy foliage with dirty hands.",
            'treatment': "Spray Sulfur-based fungicides, Neem oil, or Propiconazole for chemical control.",
            'preventive': "Plant rust-resistant varieties. Keep a wide spacing between plants. Clean organic debris.",
            'recovery': "2-3 weeks.",
            'professional': "If rust covers more than 40% of the lower leaves or leaf drop is severe."
        },
        'हिंदी': {
            'immediate': "नारंगी/भूरे रंग के धब्बों वाली पत्तियों को हटा दें। गंदे हाथों से स्वस्थ पत्तियों को छूने से बचें।",
            'treatment': "सल्फर आधारित कवकनाशी, नीम का तेल, या प्रोपिकोनाज़ोल का छिड़काव करें।",
            'preventive': "जंग-प्रतिरोधी किस्में लगाएं। पौधों के बीच पर्याप्त दूरी रखें। जैविक कचरे को साफ करें।",
            'recovery': "2-3 सप्ताह।",
            'professional': "यदि जंग 40% से अधिक निचली पत्तियों को कवर कर लेता है या भारी पत्ती गिरावट होती है।"
        },
        'తెలుగు': {
            'immediate': "నారింజ/గోధుమ రంగు మచ్చలున్న ఆకులను కోసివేయండి. సోకిన చేతులతో ఆరోగ్యకరమైన ఆకులను తాకవద్దు.",
            'treatment': "గంధకం ఆధారిత శిలీంద్ర సంహారిణి, వేప నూనె లేదా ప్రొపికోనజోల్ పిచికారీ చేయండి.",
            'preventive': "తుప్పును తట్టుకునే రకాలను ఎంచుకోండి. మొక్కల మధ్య తగిన దూరం ఉంచండి. వ్యర్థాలను శుభ్రం చేయండి.",
            'recovery': "2-3 వారాలు.",
            'professional': "తుప్పు తెగులు 40% కంటే ఎక్కువ క్రింది ఆకులకు వ్యాపిస్తే లేదా ఆకులు ఎక్కువగా రాలిపోతే."
        },
        'मराठी': {
            'immediate': "नारिंगी/तपकिरी ठिपके असलेली पाने तोडून टाका. घाणेरड्या हाताने निरोगी पानांना स्पर्श करू नका.",
            'treatment': "गंधक-आधारित बुरशीनाशक, कडुनिंबाचे तेल किंवा प्रोपिकोनॅझोल फवारा.",
            'preventive': "रोग-प्रतिरोधक जातींची निवड करा. झाडांमध्ये पुरेशी जागा ठेवा. पालापाचोळा स्वच्छ ठेवा.",
            'recovery': "२-३ आठवडे.",
            'professional': "जर गंज रोगाने ४०% पेक्षा जास्त खालची पाने बाधित झाली असतील किंवा पाने मोठ्या प्रमाणावर गळत असतील."
        }
    },
    'scab': {
        'English': {
            'immediate': "Collect and destroy fallen leaves and twigs around the tree base to remove spore sources.",
            'treatment': "Apply Copper fungicides or Lime-sulfur during early spring/bud burst.",
            'preventive': "Prune the tree crown to maximize sunlight penetration and speed up drying of foliage.",
            'recovery': "3-4 weeks.",
            'professional': "If fruits develop deep scabby lesions, start cracking, or drop prematurely."
        },
        'हिंदी': {
            'immediate': "बीजाणु स्रोतों को हटाने के लिए पेड़ के आधार के आसपास गिरे पत्तों और टहनियों को इकट्ठा कर नष्ट करें।",
            'treatment': "शुरुआती वसंत/कली फूटने के दौरान तांबा कवकनाशी या चूना-सल्फर लगाएं।",
            'preventive': "धूप के प्रवेश को बढ़ाने और पत्तियों के सूखने की प्रक्रिया को तेज करने के लिए पेड़ की छंताई करें।",
            'recovery': "3-4 सप्ताह।",
            'professional': "यदि फलों में गहरे पपड़ीदार घाव विकसित हो जाते हैं, दरारें आने लगती हैं, या वे समय से पहले गिर जाते हैं।"
        },
        'తెలుగు': {
            'immediate': "వ్యాధి వ్యాప్తిని అరికట్టడానికి చెట్టు మొదలు వద్ద రాలిన ఆకులను మరియు కొమ్మలను సేకరించి నాశనం చేయండి.",
            'treatment': "మొగ్గ తొడిగే సమయంలో రాగి శిలీంద్ర సంహారిణి లేదా సున్నం-గంధకం ద్రావణాన్ని వాడండి.",
            'preventive': "ఎండ బాగా తగలడానికి మరియు ఆకులు త్వరగా ఆరిపోవడానికి చెట్టు కొమ్మలను కత్తిరించండి.",
            'recovery': "3-4 వారాలు.",
            'professional': "కాయలపై లోతైన నల్లటి మచ్చలు ఏర్పడి, అవి పగలడం లేదా సమయానికి ముందే రాలడం జరిగితే."
        },
        'मराठी': {
            'immediate': "संसर्ग पसरू नये म्हणून झाडाच्या बुंध्याभोवती पडलेली पाने आणि फांद्या गोळा करून नष्ट करा.",
            'treatment': "पालवी फुटण्याच्या सुरुवातीला तांब्याचे बुरशीनाशक किंवा चुना-गंधक वापरा.",
            'preventive': "सूर्यप्रकाश मिळण्यासाठी आणि पाने लवकर कोरडी होण्यासाठी झाडाची नियमित छाटणी करा.",
            'recovery': "३-४ आठवडे.",
            'professional': "जर फळांवर खोलवर खपल्यांचे डाग पडले, फळे तटू लागली किंवा अकाली गळू लागली."
        }
    },
    'mildew': {
        'English': {
            'immediate': "Cut off heavily covered leaves and shoots. Do not use them as compost.",
            'treatment': "Spray Potassium bicarbonate, diluted milk solution (1:9 ratio), or Penconazole fungicide.",
            'preventive': "Water the roots directly, keeping leaves dry. Place plants in open, sunny locations.",
            'recovery': "10-14 days.",
            'professional': "If white powdery coating covers more than 50% of the entire plant foliage."
        },
        'हिंदी': {
            'immediate': "अत्यधिक प्रभावित पत्तियों और टहनियों को काट दें। उन्हें खाद के रूप में उपयोग न करें।",
            'treatment': "पोटेशियम बाइकार्बोनेट, पतला दूध का घोल (1:9 अनुपात), या पेनकोनाज़ोल कवकनाशी का छिड़काव करें।",
            'preventive': "जड़ों में सीधे पानी दें, पत्तियों को सूखा रखें। पौधों को खुले, धूप वाले स्थानों पर रखें।",
            'recovery': "10-14 दिन।",
            'professional': "यदि सफेद पाउडर जैसी परत पूरे पौधे की पत्तियों के 50% से अधिक भाग को ढक लेती है।"
        },
        'తెలుగు': {
            'immediate': "తీవ్రంగా తెల్లబూజు సోకిన ఆకులను మరియు కొమ్మలను కత్తిరించండి. వాటిని కంపొస్ట్‌లో వేయకండి.",
            'treatment': "పొటాషియం బైకార్బోనేట్, పలచని పాలు (1:9 నిష్పత్తి), లేదా పెన్కొనజోల్ శిలీంద్ర సంహారిణి పిచికారీ చేయండి.",
            'preventive': "ఆకులు తడవకుండా నేరుగా వేర్ల వద్ద నీరు పోయండి. మొక్కలను ఎండ తగిలే ప్రదేశాలలో ఉంచండి.",
            'recovery': "10-14 రోజులు.",
            'professional': "తెల్లటి బూజు పొర మొక్క యొక్క 50% కంటే ఎక్కువ ఆకులకు వ్యాపిస్తే."
        },
        'मराठी': {
            'immediate': "पांढरी बुरशी लागलेली पाने आणि फुटवे कापून टाका. त्यांचा खत म्हणून वापर करू नका.",
            'treatment': "पोटॅशियम बायकार्बोनेट, सौम्य दुधाचे द्रावण (१:९ प्रमाण) किंवा पेनकोनाझोल बुरशीनाशक फवारा.",
            'preventive': "पाने कोरडी ठेवून थेट मुळाशी पाणी द्या. झाडे मोकळ्या आणि सूर्यप्रकाश असलेल्या ठिकाणी ठेवा.",
            'recovery': "१०-१४ दिवस.",
            'professional': "जर पांढरी पावडरसारखी बुरशी संपूर्ण झाडाच्या ५०% पेक्षा जास्त पानांवर पसरली असेल."
        }
    },
    'spot': {
        'English': {
            'immediate': "Remove spotted leaves. Clean up fallen foliage from the ground.",
            'treatment': "Spray Copper Hydroxide, Mancozeb, or Neem oil extract every 10-14 days.",
            'preventive': "Mulch the soil to prevent rain splash. Space plants generously for dry air flow.",
            'recovery': "14 days.",
            'professional': "If spotting leads to rapid yellowing and premature leaf fall across the farm."
        },
        'हिंदी': {
            'immediate': "धब्बेदार पत्तियों को हटा दें। जमीन से गिरे हुए पत्तों को साफ करें।",
            'treatment': "हर 10-14 दिनों में कॉपर हाइड्रॉक्साइड, मैंकोज़ेब, या नीम के तेल के अर्क का छिड़काव करें।",
            'preventive': "बारिश के पानी के उछलने को रोकने के लिए मिट्टी की मल्चिंग करें। सूखी हवा के प्रवाह के लिए पौधों के बीच अच्छी दूरी रखें।",
            'recovery': "14 दिन।",
            'professional': "यदि धब्बों के कारण पत्तियों का तेजी से पीला पड़ना और समय से पहले गिरना शुरू हो जाए।"
        },
        'తెలుగు': {
            'immediate': "మచ్చలున్న ఆకులను తొలగించండి. నేలపై రాలిన ఆకులను శుభ్రం చేయండి.",
            'treatment': "ప్రతి 10-14 రోజులకు కాపర్ హైడ్రాక్సైడ్, మాంకోజెబ్ లేదా వేప నూనెను పిచికారీ చేయండి.",
            'preventive': "వర్షపు నీరు చిందకుండా మల్చింగ్ చేయండి. గాలి ప్రసరణ కోసం మొక్కల మధ్య తగినంత దూరం ఉంచండి.",
            'recovery': "14 రోజులు.",
            'professional': "ఆకుమచ్చల వల్ల ఆకులు త్వరగా పసుపు రంగులోకి మారి సమయానికి ముందే రాలిపోతుంటే."
        },
        'मराठी': {
            'immediate': "ठिपके असलेली पाने काढून टाका. जमिनीवर पडलेला पालापाचोळा स्वच्छ करा.",
            'treatment': "दर १०-१४ दिवसांनी कॉपर हायड्रॉक्साइड, मॅन्कोझेब किंवा कडुनिंबाच्या तेलाची फवारणी करा.",
            'preventive': "माती उडू नये म्हणून आच्छादन करा. रोपांमध्ये पुरेशी जागा ठेवा.",
            'recovery': "१४ दिवस.",
            'professional': "जर ठिपक्यांमुळे पाने वेगाने पिवळी पडून अकाली गळू लागली."
        }
    },
    'virus': {
        'English': {
            'immediate': "Pull out infected plants by their roots and burn them immediately. Do not keep them near the farm.",
            'treatment': "No chemical cure for plant viruses. Spray Imidacloprid insecticide to control vector insects (whiteflies/aphids).",
            'preventive': "Use virus-free certified seeds. Use reflective silver mulches. Install insect netting.",
            'recovery': "Incurable (Focus must be on preventing spread to healthy crops)",
            'professional': "Immediately to verify viral strain and prevent complete farm quarantine."
        },
        'हिंदी': {
            'immediate': "संक्रमित पौधों को जड़ों से उखाड़ें और तुरंत जला दें। उन्हें खेत के पास न रखें।",
            'treatment': "पादप विषाणुओं का कोई रासायनिक इलाज नहीं है। कीटवाहकों (सफेद मक्खियों/माहू) को नियंत्रित करने के लिए इमिडाक्लोप्रिड कीटनाशक का छिड़काव करें।",
            'preventive': "विषाणु-मुक्त प्रमाणित बीजों का उपयोग करें। चमकदार चांदी की मल्च का उपयोग करें। कीट जाल लगाएं।",
            'recovery': "असाध्य (ध्यान स्वस्थ फसलों में प्रसार को रोकने पर होना चाहिए)",
            'professional': "विषाणु के प्रकार की पुष्टि करने और खेत को पूरी तरह से नष्ट होने से बचाने के लिए तुरंत संपर्क करें।"
        },
        'తెలుగు': {
            'immediate': "సోకిన మొక్కలను వేర్లతో సహా పీకి వెంటనే తగలబెట్టండి. వాటిని పొలానికి దగ్గరగా ఉంచవద్దు.",
            'treatment': "మొక్కల వైరస్‌లకు రసాయన నివారణ లేదు. వాహక కీటకాలను (తెల్లదోమ/పేనుబంక) అదుపు చేయడానికి ఇమిడాక్లోప్రిడ్ పిచికారీ చేయండి.",
            'preventive': "వైరస్ లేని ధృవీకరించబడిన విత్తనాలను వాడండి. వెండి రంగు రిఫ్లెక్టివ్ మల్చింగ్ వాడండి. కీటకాల నెట్టింగ్ ఉపయోగించండి.",
            'recovery': "నివారణ లేదు (ఆరోగ్యకరమైన పంటకు వ్యాపించకుండా ఆపడంపైనే దృష్టి పెట్టాలి)",
            'professional': "వైరస్ రకాన్ని గుర్తించి, పంట మొత్తం నాశనం కాకుండా కాపాడటానికి వెంటనే నిపుణులను సంప్రదించండి."
        },
        'मराठी': {
            'immediate': "बाधित झाडे मुळासकट उपटून त्वरित जाळून टाका. ती शेताजवळ ठेवू नका.",
            'treatment': "वनस्पतींच्या विषाणूंवर कोणताही रासायनिक उपचार नाही. वाहक किडींवर (पांढरी माशी/मावा) नियंत्रणासाठी इमिडाक्लोप्रिड कीटकनाशक फवारा.",
            'preventive': "विषाणू-मुक्त प्रमाणित बियाणे वापरा. चमकदार चंदेरी आच्छादन वापरा. कीटकरोधक जाळी लावा.",
            'recovery': "असाध्य (निरोगी पिकांवर प्रसार रोखण्यावर लक्ष केंद्रित करणे आवश्यक आहे)",
            'professional': "विषाणूचा प्रकार तपासण्यासाठी आणि शेत वाचवण्यासाठी त्वरित तज्ञांशी संपर्क साधा."
        }
    },
    'mites': {
        'English': {
            'immediate': "Isolate the plant if possible. Spray undersides of leaves with high-pressure water to knock off mites.",
            'treatment': "Spray Neem oil extract, potassium soap, or Abamectin miticide.",
            'preventive': "Maintain moderate to high humidity. Keep the plants well-hydrated to reduce hot/dry stress.",
            'recovery': "7-14 days.",
            'professional': "If fine silky webs start covering the growing tips or whole foliage."
        },
        'हिंदी': {
            'immediate': "यदि संभव हो तो पौधे को अलग करें। मकड़ियों को हटाने के लिए पत्तियों के निचले हिस्से पर उच्च दबाव वाले पानी का छिड़काव करें।",
            'treatment': "नीम के तेल का अर्क, पोटेशियम साबुन, या एबामेक्टिन माइटिसाइड का छिड़काव करें।",
            'preventive': "मध्यम से उच्च आर्द्रता बनाए रखें। गर्म/सूखे तनाव को कम करने के लिए पौधों को अच्छी तरह सिंचित रखें।",
            'recovery': "7-14 दिन।",
            'professional': "यदि बारीक रेशमी जाले बढ़ते हुए सिरों या पूरी पत्तियों को ढकने लगें।"
        },
        'తెలుగు': {
            'immediate': "వీలైతే సోకిన మొక్కను వేరు చేయండి. ఆకుల వెనుక భాగంలో బలమైన నీటి ధారతో పిచికారీ చేసి పురుగులను వదిలించండి.",
            'treatment': "వేప నూనె, పొటాషియం సబ్బు ద్రావణం లేదా అబామెక్టిన్ మైటిసైడ్ పిచికారీ చేయండి.",
            'preventive': "తేమను సరిగ్గా నిర్వహించండి. వేడి/పొడి ఒత్తిడిని తగ్గించడానికి మొక్కలకు తగినంత నీరు ఇవ్వండి.",
            'recovery': "7-14 రోజులు.",
            'professional': "చిగుళ్ళ చుట్టూ లేదా ఆకులపై సన్నని పట్టు లాంటి జాలీలు ఏర్పడటం ప్రారంభిస్తే."
        },
        'मराठी': {
            'immediate': "शक्य असल्यास झाड वेगळे करा. कोळी उडवून लावण्यासाठी पानाच्या मागच्या बाजूला जोरदार पाण्याचा फवारा मारा.",
            'treatment': "कडुनिंबाच्या तेलाचा अर्क, पोटॅशियम साबण किंवा अबामेक्टिन कोळीनाशकाची फवारणी करा.",
            'preventive': "मध्यम ते उच्च आर्द्रता राखा. उष्ण/कोरड्या ताणापासून वाचवण्यासाठी झाडांना चांगले पाणी द्या.",
            'recovery': "७-१४ दिवस.",
            'professional': "जर झाडांच्या वाढणाऱ्या शेंड्यांवर किंवा संपूर्ण पालापाचोळ्यावर बारीक रेशमी जळमट दिसू लागली."
        }
    }
}

HEADINGS_EXPERT = {
    'English': {
        'title': "Agricultural Expert Advisory for {crop} in {city}",
        'practices': "1. Best Planting Practices:",
        'prep': "2. Soil Preparation Tips ({soil} soil):",
        'water': "3. Water Management:",
        'fertilizer': "4. Fertilizer Recommendations:",
        'pest': "5. Pest and Disease Control:",
        'weather': "6. Weather-Specific Precautions ({temp}°C, {humidity}% humidity):",
        'yield_time': "7. Expected Yield and Harvest Time:",
    },
    'हिंदी': {
        'title': "{city} में {crop} के लिए कृषि विशेषज्ञ सलाह",
        'practices': "1. सर्वोत्तम रोपण पद्धतियाँ:",
        'prep': "2. मिट्टी की तैयारी के सुझाव ({soil} मिट्टी):",
        'water': "3. जल प्रबंधन:",
        'fertilizer': "4. उर्वरक सिफारिशें:",
        'pest': "5. कीट और रोग नियंत्रण:",
        'weather': "6. मौसम-विशिष्ट सावधानियां ({temp}°C, {humidity}% आर्द्रता):",
        'yield_time': "7. अपेक्षित उपज और फसल कटाई का समय:",
    },
    'తెలుగు': {
        'title': "{city} లో {crop} కోసం వ్యవసాయ నిపుణుల సలహా",
        'practices': "1. ఉత్తమ నాటడం పద్ధతులు:",
        'prep': "2. నేల తయారీ చిట్కాలు ({soil} నేల):",
        'water': "3. నీటి యాజమాన్యం:",
        'fertilizer': "4. ఎరువుల సిఫార్సులు:",
        'pest': "5. తెగుళ్లు మరియు వ్యాధి నియంత్రణ:",
        'weather': "6. వాతావరణ-నిర్దిష్ట జాగ్రత్తలు ({temp}°C, {humidity}% తేమ):",
        'yield_time': "7. ఆశించిన దిగుబడి మరియు కోత సమయం:",
    },
    'मराठी': {
        'title': "{city} मध्ये {crop} साठी कृषी तज्ञांचा सल्ला",
        'practices': "1. सर्वोत्तम लागवड पद्धती:",
        'prep': "2. माती तयार करण्याच्या टिप्स ({soil} माती):",
        'water': "3. पाणी व्यवस्थापन:",
        'fertilizer': "4. खत शिफारसी:",
        'pest': "5. कीड आणि रोग नियंत्रण:",
        'weather': "6. हवामान-विशिष्ट खबरदारी ({temp}°C, {humidity}% आर्द्रता):",
        'yield_time': "7. अपेक्षित उत्पादन आणि काढणीची वेळ:",
    }
}

def normalize_language(lang_code):
    if not lang_code:
        return 'English'
    lang_lower = str(lang_code).strip().lower()
    if lang_lower in ['en', 'english']:
        return 'English'
    elif lang_lower in ['hi', 'hindi', 'हिंदी']:
        return 'हिंदी'
    elif lang_lower in ['te', 'telugu', 'తెలుగు']:
        return 'తెలుగు'
    elif lang_lower in ['mr', 'marathi', 'मराठी']:
        return 'मराठी'
    return 'English'

def get_local_treatment_advice(disease_name, language='English'):
    lang = normalize_language(language)
    
    friendly_name = disease_name.replace('__', ' ').replace('_', ' ')
    try:
        from translations import translations
        t_dict = translations.get(lang, translations['English'])
        friendly_name = t_dict.get('disease_names', {}).get(disease_name, friendly_name)
    except Exception as e:
        logger.warning(f"Error resolving translations: {e}")
        
    d_lower = disease_name.lower()
    cat = 'spot'
    if 'healthy' in d_lower:
        cat = 'healthy'
    elif 'blight' in d_lower:
        cat = 'blight'
    elif 'rot' in d_lower:
        cat = 'rot'
    elif 'rust' in d_lower:
        cat = 'rust'
    elif 'scab' in d_lower:
        cat = 'scab'
    elif 'mildew' in d_lower:
        cat = 'mildew'
    elif 'spot' in d_lower:
        cat = 'spot'
    elif 'virus' in d_lower or 'mosaic' in d_lower:
        cat = 'virus'
    elif 'mite' in d_lower:
        cat = 'mites'
        
    head = TREATMENT_HEADINGS.get(lang, TREATMENT_HEADINGS['English'])
    advice = ADVICE_CATEGORIES.get(cat, ADVICE_CATEGORIES['spot']).get(lang, ADVICE_CATEGORIES['spot']['English'])
    
    if cat == 'healthy':
        return f"<h3>{head['title'].format(disease=friendly_name)}</h3><p>{head['healthy']}</p>"
        
    html = f"""<h3>{head['title'].format(disease=friendly_name)}</h3>
<p><strong>{head['immediate']}</strong><br/>{advice['immediate']}</p>
<p><strong>{head['treatment']}</strong><br/>{advice['treatment']}</p>
<p><strong>{head['preventive']}</strong><br/>{advice['preventive']}</p>
<p><strong>{head['recovery']}</strong><br/>{advice['recovery']}</p>
<p><strong>{head['professional']}</strong><br/>{advice['professional']}</p>"""
    return html

def get_local_expert_advice(crop_type, soil_type, city, weather_data, language='English'):
    lang = normalize_language(language)
    
    crop_translations = {
        'English': {'Rice': 'Rice', 'Wheat': 'Wheat', 'Maize': 'Maize', 'Sugarcane': 'Sugarcane', 'Cotton': 'Cotton', 'Soybean': 'Soybean', 'Potato': 'Potato', 'Tomato': 'Tomato', 'Onion': 'Onion', 'Other': 'Crop'},
        'हिंदी': {'Rice': 'धान/चावल', 'Wheat': 'गेहूं', 'Maize': 'मक्का', 'Sugarcane': 'गन्ना', 'Cotton': 'कपास', 'Soybean': 'सोयाबीन', 'Potato': 'आलू', 'Tomato': 'टमाटर', 'Onion': 'प्याज', 'Other': 'फसल'},
        'తెలుగు': {'Rice': 'వరి', 'Wheat': 'గోధుమ', 'Maize': 'మొక్కజొన్న', 'Sugarcane': 'చెరకు', 'Cotton': 'పత్తి', 'Soybean': 'సోయాబీన్', 'Potato': 'బంగాళాదుంప', 'Tomato': 'టమోటా', 'Onion': 'ఉల్లిపాయ', 'Other': 'పంట'},
        'मराठी': {'Rice': 'भात/तांदूळ', 'Wheat': 'गहू', 'Maize': 'मका', 'Sugarcane': 'ऊस', 'Cotton': 'कापूस', 'Soybean': 'सोयाबीन', 'Potato': 'बटाटा', 'Tomato': 'टोमॅटो', 'Onion': 'कांदा', 'Other': 'पीक'}
    }
    
    crop_name = crop_translations.get(lang, crop_translations['English']).get(crop_type, crop_type)
    
    temp = weather_data.get('temp', 28)
    humidity = weather_data.get('humidity', 60)
    desc = weather_data.get('description', 'Clear')
    
    head = HEADINGS_EXPERT.get(lang, HEADINGS_EXPERT['English'])
    
    templates = {
        'Rice': {
            'English': {
                'practices': "Sow high-quality seeds in a nursery bed first. Transplant 21-25 days old seedlings into puddled fields with a spacing of 15-20 cm.",
                'prep': f"Plow the field 2-3 times. In {soil_type} soil, puddle thoroughly to create an impermeable layer that helps retain water.",
                'water': "Maintain 2-5 cm of standing water during transplanting and tillering stages. Drain the water completely 10-15 days before harvesting.",
                'fertilizer': "Apply basal dose of NPK (120:60:60 kg/ha). Apply Nitrogen in 3 splits (basal, tillering, panicle initiation) and apply Zinc Sulfate.",
                'pest': "Watch for Stem Borer and Leaf Folder. Spray Neem Oil (1500 ppm) or use Bacillus thuringiensis. Use pheromone traps.",
                'weather': f"Current weather is {desc} at {temp}°C with {humidity}% humidity. High humidity can attract fungal blast; ensure active drainage.",
                'yield_time': "Expected yield: 4.5 to 6.0 tonnes per hectare. Harvest when 80-85% of the panicles turn golden yellow (115-135 days)."
            },
            'हिंदी': {
                'practices': "पहले नर्सरी बेड में उच्च गुणवत्ता वाले बीज बोएं। कीचड़युक्त खेतों में 15-20 सेमी की दूरी पर 21-25 दिन पुराने पौधों का रोपण करें।",
                'prep': f"खेत की 2-3 बार जुताई करें। {soil_type} मिट्टी में, पानी रोकने में मदद करने के लिए एक अभेद्य परत बनाने के लिए अच्छी तरह से कीचड़ (पडलिंग) तैयार करें।",
                'water': "रोपाई और कल्ले फूटने के चरणों के दौरान 2-5 सेमी खड़ा पानी बनाए रखें। कटाई से 10-15 दिन पहले पानी पूरी तरह से निकाल दें।",
                'fertilizer': "एनपीके (120:60:60 किग्रा/हेक्टेयर) की आधार खुराक डालें। नाइट्रोजन को 3 भागों में डालें और जिंक सल्फेट का प्रयोग करें।",
                'pest': "तना छेदक और पत्ती लपेटक पर नजर रखें। नीम का तेल (1500 पीपीएम) छिड़कें या फेरोमोन ट्रैप का उपयोग करें।",
                'weather': f"वर्तमान मौसम {temp}°C पर {desc} है और {humidity}% आर्द्रता है। उच्च आर्द्रता से फंगल ब्लास्ट हो सकता है; जल निकासी सुनिश्चित करें।",
                'yield_time': "अपेक्षित उपज: 4.5 से 6.0 टन प्रति हेक्टेयर। जब 80-85% बालियां सुनहरी पीली हो जाएं तो कटाई करें (115-135 दिन)।"
            },
            'తెలుగు': {
                'practices': "మొదట నారుమడిలో నాణ్యమైన విత్తనాలు చల్లండి. 21-25 రోజుల వయసు గల నారును 15-20 సెం.మీ దూరంలో నాటండి.",
                'prep': f"నేలను 2-3 సార్లు దున్నండి. {soil_type} నేలలో, నీరు నిల్వ ఉండేలా దమ్ము (పడ్లింగ్) బాగా చేయండి.",
                'water': "నాటడం మరియు పిలకలు వచ్చే దశలలో 2-5 సెం.మీ నీరు నిల్వ ఉండేలా చూసుకోండి. కోతకు 10-15 రోజుల ముందు నీటిని పూర్తిగా తీసివేయండి.",
                'fertilizer': "NPK ఎరువులను (120:60:60 కిలోలు/హెక్టారు) వేయండి. నత్రజనిని 3 విడతలుగా వేసి, జింక్ సల్ఫేట్ కూడా వాడండి.",
                'pest': "కాండం తొలిచే పురుగు మరియు ఆకుముడుత పురుగును గమనించండి. వేప నూనె పిచికారీ చేయండి లేదా ఫెరోమోన్ బుట్టలు పెట్టండి.",
                'weather': f"ప్రస్తుత వాతావరణం {temp}°C వద్ద {desc} గా ఉంది, తేమ {humidity}%. ఎక్కువ తేమ వల్ల అగ్గితెగులు రావచ్చు; నీరు నిల్వ ఉండకుండా చూసుకోండి.",
                'yield_time': "ఆశించిన దిగుబడి: హెక్టారుకు 4.5 నుండి 6.0 టన్నులు. 80-85% వెన్నులు బంగారు పసుపు రంగులోకి మారినప్పుడు కోయండి (115-135 రోజులు)."
            },
            'मराठी': {
                'practices': "प्रथम रोपवाटिकेत दर्जेदार बियाणे पेरा. २१-२५ दिवस जुनी रोपे १५-२० सेमी अंतरावर चिखल केलेल्या शेतात लावा.",
                'prep': f"शेत २-३ वेळा नांगरा. {soil_type} मातीमध्ये, पाणी धरून ठेवण्यासाठी चिखलणी (पडलिंग) चांगल्या प्रकारे करा.",
                'water': "पुनर्लागवड आणि फुटवे येण्याच्या काळात २-५ सेमी पाणी साचवून ठेवा. काढणीच्या १०-१५ दिवस आधी पाणी पूर्णपणे काढून टाका.",
                'fertilizer': "NPK (१२०:६०:६० किलो/हेक्टर) खताचा पहिला हप्ता द्या. नायट्रोजन ३ टप्प्यात द्या आणि झिंक सल्फेटचा वापर करा.",
                'pest': "खोडकिडा आणि पाने गुंडाळणाऱ्या अळीवर लक्ष ठेवा. कडुनिंबाचे तेल (१५०० पीपीएम) फवारा किंवा कामगंध सापळे वापरा.",
                'weather': f"सध्याचे हवामान {temp}°C वर {desc} असून आर्द्रता {humidity}% आहे. जास्त आर्द्रतेमुळे करपा रोग येऊ शकतो; निचरा चांगला ठेवा.",
                'yield_time': "अकाली किंवा जास्त पाऊस पाणी साचल्यास नुकसान करू शकते. अपेक्षित उत्पादन: ४.५ ते ६.० टन प्रति हेक्टर. लोंब्या पिवळ्या झाल्यावर कापणी करा."
            }
        },
        'Tomato': {
            'English': {
                'practices': "Raise healthy seedlings under shade net. Transplant with 60x45 cm spacing. Implement stakes early to support growth and protect fruits.",
                'prep': f"Plow deeply and incorporate 20-25 tons/ha of compost. In {soil_type} soil, ensure raised beds are formed to prevent water stagnation.",
                'water': "Drip irrigation is highly recommended. Keep soil uniformly moist. Water early in the morning, avoiding overhead leaves.",
                'fertilizer': "Apply NPK (60:80:60 kg/ha) basally. Apply top dressing of Nitrogen and Potassium at fruit set. Spray Calcium Nitrate to prevent blossom-end rot.",
                'pest': "Monitor for Fruit Borer, Whiteflies, and Leaf Miners. Use yellow sticky traps, plant marigolds as decoy, and spray Neem oil or Spinosad.",
                'weather': f"Current weather is {desc} at {temp}°C with {humidity}% humidity. High humidity can trigger Early Blight; prune lower leaves to improve airflow.",
                'yield_time': "Expected yield: 20 to 35 tonnes per hectare. Start picking mature red fruits from 70-85 days after transplanting."
            },
            'हिंदी': {
                'practices': "शेड नेट के नीचे स्वस्थ पौधे तैयार करें। 60x45 सेमी की दूरी पर रोपण करें। लंबवत विकास और फलों की सुरक्षा के लिए डंडों का सहारा दें।",
                'prep': f"गहरी जुताई करें और 20-25 टन/हेक्टेयर खाद मिलाएं। {soil_type} मिट्टी में, पानी जमा होने से रोकने के लिए उठी हुई क्यारियां (रेज्ड बेड) बनाएं।",
                'water': "ड्रिप सिंचाई की अत्यधिक सिफारिश की जाती है। मिट्टी को समान रूप से नम रखें। सुबह जल्दी पानी दें, पत्तियों पर ऊपर से पानी डालने से बचें।",
                'fertilizer': "एनपीके (60:80:60 किग्रा/हेक्टेयर) आधार के रूप में डालें। फल बनते समय नाइट्रोजन और पोटेशियम का टॉप ड्रेसिंग करें। कैल्शियम नाइट्रेट का छिड़काव करें।",
                'pest': "फल छेदक, सफेद मक्खियों और लीफ माइनर्स की निगरानी करें। पीले चिपचिपे जाल का प्रयोग करें और गेंदे के पौधे सह-फसल के रूप में लगाएं।",
                'weather': f"वर्तमान मौसम {temp}°C पर {desc} है और {humidity}% आर्द्रता है। उच्च आर्द्रता से अगेती झुलसा रोग हो सकता है; हवा के प्रवाह के लिए निचली पत्तियां काटें।",
                'yield_time': "अपेक्षित उपज: 20 से 35 टन प्रति हेक्टेयर। रोपण के 70-85 दिनों के बाद पके हुए लाल फलों की तुड़ाई शुरू करें।"
            },
            'తెలుగు': {
                'practices': "నీడ నిచ్చే నెట్ కింద నాణ్యమైన నారు పెంచండి. 60x45 సెం.మీ దూరంలో నాటండి. తీగలు ఎదగడానికి మరియు కాయలు నేలకు తగలకుండా కర్రలను కట్టండి.",
                'prep': f"నేలను బాగా దున్ని హెక్టారుకు 20-25 టన్నుల కంపోస్ట్ కలపండి. {soil_type} నేలలో, నీరు నిల్వ ఉండకుండా ఎత్తైన మడులను తయారు చేయండి.",
                'water': "బిందు సేద్యం (డ్రిప్) అత్యంత ఉత్తమం. నేలను సమానంగా తేమగా ఉంచండి. పొద్దున్నే నీరు పెట్టండి, ఆకులపై నీరు చిలకరించవద్దు.",
                'fertilizer': "NPK ఎరువులను (60:80:60 కిలోలు/హెక్టారు) బేసల్‌గా వేయండి. కాయలు పడే సమయంలో నత్రజని, పొటాషియం అందించండి. కాయ కుళ్ళు నివారణకు క్యాల్షియం పిచికారీ చేయండి.",
                'pest': "కాయ తొలిచే పురుగు, తెల్లదోమల ఉధృతిని గమనించండి. పసుపు జిగురు అట్టలను వాడండి మరియు బంతి మొక్కలను అంతర పంటగా నాటండి.",
                'weather': f"ప్రస్తుత వాతావరణం {temp}°C వద్ద {desc} గా ఉంది, తేమ {humidity}%. ఎక్కువ తేమ వల్ల ఆకుమచ్చ తెగులు రావచ్చు; గాలి ప్రసరణకు క్రింది ఆకులను కత్తిరించండి.",
                'yield_time': "ఆశించిన దిగుబడి: హెక్టారుకు 20 నుండి 35 టన్నులు. నాటిన 70-85 రోజుల నుండి పండిన ఎర్రటి కాయలను కోయడం ప్రారంభించండి."
            },
            'मराठी': {
                'practices': "शेडनेटमध्ये निरोगी रोपे तयार करा. ६०x४५ सेमी अंतरावर पुनर्लागवड करा. झाडांना आधार देण्यासाठी लवकर काठ्या बांधा.",
                'prep': f"खोल नांगरणी करा आणि २०-२५ टन/हेक्टर शेणखत मिसळा. {soil_type} मातीमध्ये, पाणी साचू नये म्हणून गादी वाफे (रेज्ड बेड) तयार करा.",
                'water': "ठिबक सिंचनाचा वापर अत्यंत फायदेशीर ठरेल. मातीमध्ये समप्रमाणात ओलावा ठेवा. सकाळी लवकर पाणी द्या, पानांवर पाणी टाकू नका.",
                'fertilizer': "NPK (६०:८0:६० किलो/हेक्टर) खत द्या. फळधारणेच्या वेळी नायट्रोजन आणि पोटॅशियम द्या. फळ कुजणे रोखण्यासाठी कॅल्शियम नायट्रेट फवारा.",
                'pest': "फळ पोखरणारी अळी, पांढऱ्या माशी आणि पानावरील पोखरणाऱ्या किडींवर लक्ष ठेवा. पिवळे चिकट सापळे वापरा आणि झेंडूची आंतरलागवड करा.",
                'weather': f"सध्याचे हवामान {temp}°C वर {desc} असून आर्द्रता {humidity}% आहे. जास्त आर्द्रतेमुळे लवकर येणारा करपा येऊ शकतो; खालची पाने छाटा.",
                'yield_time': "अपेक्षित उत्पादन: २० ते ३५ टन प्रति हेक्टर. पुनर्लागवडीनंतर ७०-८५ दिवसांनी लाल पक्व फळे काढण्यास सुरुवात करा."
            }
        },
        'Generic': {
            'English': {
                'practices': f"Ensure standard seed selection and treatment for {crop_name}. Maintain proper planting depth and line-to-line spacing suitable for local conditions.",
                'prep': f"Plow the land 2-3 times to secure a fine tilth. Incorporate well-decomposed organic manure. {soil_type} soil requires careful water management.",
                'water': f"Provide irrigation based on crop growth stages. Avoid excessive irrigation to prevent root diseases. Maintain consistent soil moisture.",
                'fertilizer': "Apply balanced doses of NPK fertilizers along with micronutrients as per soil test recommendations.",
                'pest': "Inspect crops regularly for early insect infestations. Use light traps and biological agents before applying chemical pesticides.",
                'weather': f"Current weather: {desc}, Temp: {temp}°C, Humidity: {humidity}%. Adjust irrigation schedules to avoid stress.",
                'yield_time': "Yield and harvest time depend on the specific crop variety. Follow standard maturation indices for harvesting."
            },
            'हिंदी': {
                'practices': f"{crop_name} के लिए मानक बीज चयन और उपचार सुनिश्चित करें। स्थानीय परिस्थितियों के अनुकूल उचित रोपण गहराई और दूरी बनाए रखें।",
                'prep': f"महीन जुताई के लिए भूमि की 2-3 बार जुताई करें। अच्छी तरह से सड़ी हुई जैविक खाद मिलाएं। {soil_type} मिट्टी में जल प्रबंधन सावधानी से करें।",
                'water': f"फसल वृद्धि चरणों के आधार पर सिंचाई प्रदान करें। जड़ों के रोगों को रोकने के लिए अत्यधिक सिंचाई से बचें। मिट्टी की नमी बनाए रखें।",
                'fertilizer': "मिट्टी परीक्षण सिफारिशों के अनुसार सूक्ष्म पोषक तत्वों के साथ एनपीके उर्वरकों की संतुलित खुराक डालें।",
                'pest': "शुरुआती कीटों के प्रकोप के लिए नियमित रूप से फसलों का निरीक्षण करें। रासायनिक कीटनाशकों से पहले जैविक एजेंटों का उपयोग करें।",
                'weather': f"वर्तमान मौसम: {desc}, तापमान: {temp}°C, आर्द्रता: {humidity}%। तनाव से बचने के लिए सिंचाई कार्यक्रम को समायोजित करें।",
                'yield_time': "उपज और कटाई का समय विशिष्ट फसल किस्म पर निर्भर करता है। कटाई के लिए मानक परिपक्वता सूचकांकों का पालन करें।"
            },
            'తెలుగు': {
                'practices': f"{crop_name} పంటకు సరైన విత్తన ఎంపిక మరియు శుద్ధి చేయండి. స్థానిక పరిస్థితులకు తగినట్లుగా సరైన లోతు మరియు వరుసల మధ్య దూరం పాటించండి.",
                'prep': f"నేలను 2-3 సార్లు బాగా దున్నండి. బాగా కుళ్ళిన పశువుల ఎరువును కలపండి. {soil_type} నేలలో నీటి యాజమాన్యంపై ప్రత్యేక శ్రద్ధ పెట్టండి.",
                'water': f"పంట ఎదుగుదల దశలను బట్టి నీటి తడులు ఇవ్వండి. వేరు కుళ్ళు తెగుళ్ళను నివారించడానికి ఎక్కువ నీరు పెట్టవద్దు. తగినంత తేమను ఉంచండి.",
                'fertilizer': "నేల పరీక్షల ఆధారంగా సిఫార్సు చేసిన ఎరువులతో పాటు సూక్ష్మ పోషకాలను కూడా సమతుల్యంగా వేయండి.",
                'pest': "పంటను ఆశించే పురుగులను ముందుగానే గుర్తించడానికి నిరంతరం పర్యవేక్షించండి. రసాయన మందుల కంటే ముందు జీవ నియంత్రణ పద్ధతులు వాడండి.",
                'weather': f"ప్రస్తుత వాతావरणం: {desc}, ఉష్ణోగ్రత: {temp}°C, తేమ: {humidity}%. వాతావరణాన్ని బట్టి నీటి తడులను సర్దుబాటు చేయండి.",
                'yield_time': "దిగుబడి మరియు పంట కోత సమయం ఆయా రకాలను బట్టి ఉంటుంది. పంట పూర్తిగా పండిన తర్వాతే కోతలు చేపట్టండి."
            },
            'मराठी': {
                'practices': f"{crop_name} पिकासाठी प्रमाणित बियाणे आणि बीजप्रक्रिया वापरा. स्थानिक परिस्थितीनुसार लागवडीची खोली आणि अंतर योग्य ठेवा.",
                'prep': f"जमीन २-३ वेळा नांगरून मऊ करा. चांगले कुजलेले शेणखत जमिनीत मिसळा. {soil_type} मातीमध्ये पाणी व्यवस्थापन काळजीपूर्वक करा.",
                'water': f"पिकाच्या वाढीच्या अवस्थेनुसार पाणी द्या. मूळ कुजणे रोखण्यासाठी जास्त पाणी देणे टाळा. मातीत योग्य ओलावा टिकवून ठेवा.",
                'fertilizer': "माती परीक्षणाच्या शिफारशीनुसार सूक्ष्म अन्नद्रव्यांसह NPK खतांचा संतुलित वापर करा.",
                'pest': "किडींच्या प्रादुर्भावासाठी पिकांचे नियमित निरीक्षण करा. रासायनिक कीटकनाशकांपूर्वी जैविक उपायांचा अवलंब करा.",
                'weather': f"सध्याचे हवामान: {desc}, तापमान: {temp}°C, आर्द्रता: {humidity}%. पिकाला ताण बसू नये म्हणून पाणी देण्याचे नियोजन करा.",
                'yield_time': "उत्पादन आणि काढणीचा कालावधी पिकाच्या जातीवर अवलंबून असतो. पीक पूर्णपणे पक्व झाल्यावरच काढणी करा."
            }
        }
    }
    
    crop_key = crop_type if crop_type in templates else 'Generic'
    crop_advice = templates.get(crop_key, templates['Generic']).get(lang, templates['Generic']['English'])
    
    html = f"""<h2>{head['title'].format(crop=crop_name, city=city)}</h2>
<p><strong>{head['practices']}</strong><br/>{crop_advice['practices']}</p>
<p><strong>{head['prep'].format(soil=soil_type)}</strong><br/>{crop_advice['prep']}</p>
<p><strong>{head['water']}</strong><br/>{crop_advice['water']}</p>
<p><strong>{head['fertilizer']}</strong><br/>{crop_advice['fertilizer']}</p>
<p><strong>{head['pest']}</strong><br/>{crop_advice['pest']}</p>
<p><strong>{head['weather'].format(temp=temp, humidity=humidity)}</strong><br/>{crop_advice['weather']}</p>
<p><strong>{head['yield_time']}</strong><br/>{crop_advice['yield_time']}</p>"""
    return html

# Function to get chatbot response
def get_chatbot_response(prompt, selected_language):
    try:
        # Log the API key status (masked for security)
        if nvidia_api_key:
            masked_key = nvidia_api_key[:8] + '...' + nvidia_api_key[-4:]
            logger.info(f"Using NVIDIA API key: {masked_key}")
        else:
            logger.error("NVIDIA API key is missing!")
            return "Error: API key not configured"

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {nvidia_api_key}"
        }
        
        # Add language instruction to the prompt
        language_prompt = f"""You must respond ONLY in {selected_language} language. Never use any other language in your response.

{prompt}"""
        
        data = {
            "model": "nvidia/llama-3.1-nemotron-70b-instruct",
            "messages": [
                {
                    "role": "system",
                    "content": f"You are an expert plant pathologist and agricultural advisor. You must respond ONLY in {selected_language} language. Never use any other language in your response."
                },
                {
                    "role": "user",
                    "content": language_prompt
                }
            ],
            "temperature": 0.5,
            "top_p": 1,
            "max_tokens": 1024,
            "stream": False
        }
        
        logger.info(f"Making AI API request with prompt: {prompt[:100]}...")
        logger.info(f"Request URL: https://integrate.api.nvidia.com/v1/chat/completions")
        # Don't log full request data with API key - just log model and message count
        logger.info(f"Request - Model: nvidia/llama-3.1-nemotron-70b-instruct, Messages: 2")
        
        # Use the correct API endpoint
        response = requests.post(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            headers=headers,
            json=data,
            timeout=30
        )
        
        logger.info(f"AI API Response Status: {response.status_code}")
        logger.info(f"AI API Response Headers: {response.headers}")
        logger.info(f"AI API Response: {response.text}")
        
        if response.status_code == 200:
            result = response.json()
            advice = result["choices"][0]["message"]["content"].strip()
            logger.info(f"Successfully received advice: {advice[:100]}...")
            return advice
        else:
            error_msg = f"AI API Error: Status code {response.status_code}"
            logger.error(error_msg)
            logger.error(f"Response text: {response.text}")
            return f"Error getting advice: {error_msg}"

    except requests.exceptions.Timeout:
        error_msg = "AI API request timed out after 30 seconds"
        logger.error(error_msg)
        return f"Error getting advice: {error_msg}"
    except requests.exceptions.RequestException as e:
        error_msg = f"AI API request failed: {str(e)}"
        logger.error(error_msg)
        return f"Error getting advice: {error_msg}"
    except Exception as e:
        error_msg = f"AI API Error: {str(e)}"
        logger.error(error_msg)
        return f"Error getting advice: {error_msg}"

# Load the model at startup (with caching)
def load_model():
    global _cached_model
    try:
        if _cached_model is not None:
            logger.info("Using cached model")
            return _cached_model

        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plant_disease_model.h5')
        logger.info(f"Attempting to load model from: {model_path}")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at: {model_path}")

        # Reconstruct the model architecture and load weights by name.
        base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None)
        x = base_model.output
        x = GlobalAveragePooling2D(name='global_average_pooling2d')(x)
        x = Dense(128, activation='relu', name='dense')(x)
        x = Dropout(0.3, name='dropout')(x)
        outputs = Dense(len(class_names), activation='softmax', name='dense_1')(x)
        model = Model(inputs=base_model.input, outputs=outputs)

        model.load_weights(model_path, by_name=True)
        logger.info("Model architecture reconstructed and weights loaded successfully")

        _cached_model = model
        return model

    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        logger.error(f"Error details: {traceback.format_exc()}")
        raise

# Function to get treatment advice from AI
def get_treatment_advice(disease_name, language='English'):
    """Get treatment advice for the detected disease using AI API or high-quality local fallback"""
    
    # Check if a valid API key exists
    has_valid_key = nvidia_api_key and nvidia_api_key != 'your_nvidia_api_key' and len(nvidia_api_key) > 10
    
    if not has_valid_key:
        logger.info(f"NVIDIA API key not configured or is placeholder. Using local fallback treatment advice for: {disease_name}")
        return get_local_treatment_advice(disease_name, language)
        
    try:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {nvidia_api_key}"
        }
        
        prompt = f"""You are an expert plant pathologist. Provide detailed treatment advice for {disease_name} in {language} language only. Do not use any other language.

        Include the following information in {language}:
        1. Immediate actions to take
        2. Recommended treatments/medicines
        3. Preventive measures
        4. Expected recovery time
        5. When to seek professional help
        
        Format the response in clear, easy-to-follow steps. Remember to respond ONLY in {language} language."""
        
        data = {
            "model": "nvidia/llama-3.1-nemotron-70b-instruct",
            "messages": [
                {
                    "role": "system",
                    "content": f"You are an expert plant pathologist and agricultural advisor. You must respond ONLY in {language} language. Never use any other language in your response."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.5,
            "top_p": 1,
            "max_tokens": 1024,
            "stream": False
        }
        
        logger.info(f"Making AI API request for disease: {disease_name} in {language}")
        response = requests.post(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            headers=headers,
            json=data,
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            if "choices" in result and len(result["choices"]) > 0:
                advice = result["choices"][0]["message"]["content"].strip()
                logger.info(f"Successfully received treatment advice for {disease_name} from NVIDIA API")
                return advice
            else:
                logger.warning("Invalid response format from NVIDIA API. Using local fallback.")
        else:
            logger.warning(f"NVIDIA API returned error status: {response.status_code}. Using local fallback.")
            
    except Exception as e:
        logger.error(f"Error calling NVIDIA API for treatment advice: {str(e)}. Using local fallback.")
        
    # Return local fallback advice if API failed
    return get_local_treatment_advice(disease_name, language)

# Function to predict disease
def predict_disease(image_path):
    try:
        # Load the model
        model = load_model()
        if model is None:
            raise ValueError("Failed to load model")
        
        # Read and preprocess the image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Failed to read image")
            
        processed_image = preprocess_image(image)
        
        # Make prediction
        predictions = model.predict(processed_image, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class])
        
        # Get disease name
        disease_name = class_names[predicted_class]
        
        return {
            'disease': disease_name,
            'confidence': confidence
        }
        
    except Exception as e:
        logger.error(f"Error in predict_disease: {str(e)}")
        logger.error(f"Error details: {traceback.format_exc()}")
        raise

# Route for disease prediction
@app.route('/api/predict', methods=['POST'])
def predict():
    """Handle disease prediction requests"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image selected'}), 400
        
        # Get the selected language from the request
        selected_language = request.form.get('language', 'English')
        
        # Save the uploaded file temporarily
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file.filename))
        file.save(temp_path)
        
        try:
            # Get prediction from model
            prediction = predict_disease(temp_path)
            
            if prediction:
                disease_name = prediction['disease']
                confidence = prediction['confidence']
                
                # Get treatment advice in the selected language
                treatment = get_treatment_advice(disease_name, selected_language)
                
                return jsonify({
                    'disease': disease_name,
                    'confidence': confidence,
                    'treatment': treatment
                })
            else:
                return jsonify({'error': 'Failed to get prediction'}), 500
                
        finally:
            # Clean up the temporary file
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
    except Exception as e:
        logger.error(f"Error in predict route: {str(e)}")
        return jsonify({'error': str(e)}), 500

# Route for expert advice
@app.route('/api/expert-advice', methods=['POST', 'OPTIONS'])
def get_expert_advice():
    if request.method == 'OPTIONS':
        return '', 200
    
    try:
        data = request.get_json()
        print("Received request data:", data)
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        city = data.get('city')
        crop_type = data.get('cropType')
        soil_type = data.get('soilType')
        language = data.get('language', 'English')
        
        if not all([city, crop_type, soil_type]):
            return jsonify({'error': 'Missing required parameters'}), 400
        
        print(f"Getting advice for {crop_type} in {city} with {soil_type} soil")
        
        # Get weather data
        weather_data = get_weather_data(city)
        if not weather_data:
            return jsonify({'error': 'Failed to fetch weather data'}), 500
        
        # Check if a valid NVIDIA API key exists
        has_valid_key = nvidia_api_key and nvidia_api_key != 'your_nvidia_api_key' and len(nvidia_api_key) > 10
        
        if not has_valid_key:
            print("NVIDIA API key not configured or is placeholder. Using local fallback expert advice.")
            advice = get_local_expert_advice(crop_type, soil_type, city, weather_data, language)
        else:
            try:
                # Get AI advice
                prompt = f"""
                You are an expert agricultural advisor. Provide detailed farming advice for {crop_type} in {language} language only. Do not use any other language.

                Consider the following details:
                - Location: {city}
                - Soil type: {soil_type}
                - Current weather: {weather_data['description']}
                - Temperature: {weather_data['temp']}°C
                - Humidity: {weather_data['humidity']}%
                - Wind speed: {weather_data['wind_speed']} m/s
                
                Include the following sections in {language}:
                1. Best planting practices
                2. Soil preparation tips
                3. Water management
                4. Fertilizer recommendations
                5. Pest control measures
                6. Weather-specific precautions
                7. Expected yield and harvest time

                Remember to provide the entire response in {language} language only.
                """
                advice = get_chatbot_response(prompt, language)
                if not advice or advice.startswith("Error"):
                    print("NVIDIA API request failed or returned error. Using local fallback expert advice.")
                    advice = get_local_expert_advice(crop_type, soil_type, city, weather_data, language)
            except Exception as ex:
                print(f"Exception during NVIDIA API request: {ex}. Using local fallback expert advice.")
                advice = get_local_expert_advice(crop_type, soil_type, city, weather_data, language)
        
        if not advice:
            return jsonify({'error': 'Failed to generate agricultural advice'}), 500
            
        return jsonify({
            'advice': advice,
            'weather': weather_data
        })
    
    except Exception as e:
        print(f"Error in expert advice: {str(e)}")
        return jsonify({'error': str(e)}), 500

# Route for testing API connection
@app.route('/api/test-ai', methods=['GET', 'OPTIONS'])
def test_ai():
    if request.method == 'OPTIONS':
        return '', 200
        
    try:
        # Check if local model exists and is healthy
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plant_disease_model.h5')
        local_model_ok = os.path.exists(model_path)
        
        # Check if valid API key is configured
        has_valid_key = nvidia_api_key and nvidia_api_key != 'your_nvidia_api_key' and len(nvidia_api_key) > 10
        
        if not has_valid_key:
            if local_model_ok:
                logger.info("AI test-ai called: NVIDIA key not set but local TensorFlow model is healthy. Returning success in demo/local mode.")
                return jsonify({
                    "status": "success",
                    "message": "AI System Ready (Local Demo Mode active)",
                    "mode": "local_demo",
                    "details": "Using highly optimized local deep learning and rule-based fallback advisory."
                })
            else:
                return jsonify({
                    "status": "error",
                    "message": "Local model file plant_disease_model.h5 not found in backend directory.",
                    "details": "Model file missing."
                }), 500
        
        # Log the API key status (masked for security)
        masked_key = nvidia_api_key[:8] + '...' + nvidia_api_key[-4:]
        logger.info(f"Testing real AI API with key: {masked_key}")

        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {nvidia_api_key}'
        }
        
        data = {
            "model": "nvidia/llama-3.1-nemotron-70b-instruct",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful AI assistant."
                },
                {
                    "role": "user",
                    "content": "Hello, this is a test message."
                }
            ],
            "temperature": 0.5,
            "top_p": 1,
            "max_tokens": 100,
            "stream": False
        }
        
        logger.info("Sending test request to NVIDIA API...")
        response = requests.post(
            'https://integrate.api.nvidia.com/v1/chat/completions',
            headers=headers,
            json=data,
            timeout=10
        )
        
        if response.status_code == 200:
            logger.info("AI API test successful")
            return jsonify({
                "status": "success",
                "message": "AI API connection successful",
                "response": response.json()
            })
        else:
            logger.warning(f"AI API returned error status: {response.status_code}. Using local demo fallback.")
            if local_model_ok:
                return jsonify({
                    "status": "success",
                    "message": "AI System Ready (Local Demo Mode fallback)",
                    "mode": "local_fallback",
                    "details": f"API status: {response.status_code}. Falling back to local advisory."
                })
            else:
                return jsonify({
                    "status": "error",
                    "message": f"AI API failed with status {response.status_code} and local model is missing.",
                    "details": response.text
                }), 500
        
    except Exception as e:
        logger.error(f"AI API connection error: {str(e)}")
        if local_model_ok:
            return jsonify({
                "status": "success",
                "message": "AI System Ready (Local Demo Mode fallback)",
                "mode": "local_fallback",
                "details": f"Connection error: {str(e)}. Falling back to local advisory."
            })
        return jsonify({
            "status": "error",
            "message": f"AI API connection error: {str(e)}",
            "details": str(e)
        }), 500

# Route for testing API connection
@app.route('/api/test-connection', methods=['GET'])
def test_connection():
    try:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {nvidia_api_key}"
        }
        
        data = {
            "model": "nvidia/llama-3.1-nemotron-70b-instruct",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Say hello and confirm you are working."}
            ],
            "temperature": 0.5,
            "top_p": 1,
            "max_tokens": 100,
            "stream": False
        }
        
        print("Testing API connection...")
        response = requests.post(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            headers=headers,
            json=data,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            print("API connection successful")
            return jsonify({
                "status": "success",
                "message": "API connection successful",
                "response": result["choices"][0]["message"]["content"].strip()
            })
        else:
            print(f"API Error: Status code {response.status_code}")
            return jsonify({
                "status": "error",
                "message": f"API Error: Status code {response.status_code}",
                "details": response.text
            }), 500
        
    except Exception as e:
        print(f"API connection error: {str(e)}")
        return jsonify({
            "status": "error",
            "message": "API connection failed",
            "details": str(e)
        }), 500

# Route for getting translations
@app.route('/api/translations', methods=['GET'])
def get_translations():
    try:
        language = request.args.get('language', 'English')
        print(f"Getting translations for language: {language}")
        
        # Import translations from the translations module
        from translations import translations
        
        # Return translations for the requested language, or English as fallback
        return jsonify(translations.get(language, translations['English']))
    except Exception as e:
        print(f"Error getting translations: {str(e)}")
        return jsonify({"error": str(e)}), 500

# Root route
@app.route('/')
def home():
    return jsonify({
        "status": "ok",
        "message": "Farm Health Backend API",
        "version": "1.0",
        "endpoints": {
            "predict": "/api/predict",
            "expert-advice": "/api/expert-advice",
            "test": "/test"
        }
    })

# Add a test route
@app.route('/test')
def test():
    return jsonify({"status": "ok", "message": "Flask server is running"})

@app.route('/api/upload-disease', methods=['POST'])
def upload_disease():
    try:
        if 'diseaseName' not in request.form:
            return jsonify({'error': 'Disease name is required'}), 400

        disease_name = request.form['diseaseName']
        upload_folder = app.config['UPLOAD_FOLDER']
        disease_folder = os.path.join(upload_folder, disease_name)

        # Create disease folder if it doesn't exist
        if not os.path.exists(disease_folder):
            os.makedirs(disease_folder)

        # Get all image files from the request
        uploaded_files = []
        for key in request.files:
            if key.startswith('image'):
                file = request.files[key]
                if file and file.filename:
                    filename = secure_filename(file.filename)
                    # Add timestamp to filename to make it unique
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    filename = f"{timestamp}_{filename}"
                    file_path = os.path.join(disease_folder, filename)
                    file.save(file_path)
                    uploaded_files.append(filename)

        if not uploaded_files:
            return jsonify({'error': 'No images were uploaded'}), 400

        return jsonify({
            'message': 'Images uploaded successfully',
            'uploaded_files': uploaded_files,
            'disease_folder': disease_folder
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Database API Endpoints
@app.route('/api/auth/register', methods=['POST'])
def register():
    """Register a new user"""
    try:
        data = request.get_json()
        
        if not data or not data.get('username') or not data.get('email') or not data.get('password'):
            return jsonify({'error': 'Missing required fields'}), 400
        
        # Check if user already exists
        if User.query.filter_by(username=data['username']).first():
            return jsonify({'error': 'Username already exists'}), 400
        
        if User.query.filter_by(email=data['email']).first():
            return jsonify({'error': 'Email already exists'}), 400
        
        # Create new user
        user = User(username=data['username'], email=data['email'])
        user.set_password(data['password'])
        db.session.add(user)
        db.session.commit()
        
        logger.info(f"New user registered: {data['username']}")
        return jsonify({'message': 'User registered successfully', 'user': user.to_dict()}), 201
    
    except Exception as e:
        db.session.rollback()
        logger.error(f"Registration error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/auth/login', methods=['POST'])
def login():
    """Login user"""
    try:
        data = request.get_json()
        
        if not data or not data.get('username') or not data.get('password'):
            return jsonify({'error': 'Missing username or password'}), 400
        
        user = User.query.filter_by(username=data['username']).first()
        
        if not user or not user.check_password(data['password']):
            return jsonify({'error': 'Invalid username or password'}), 401
        
        logger.info(f"User logged in: {data['username']}")
        return jsonify({'message': 'Login successful', 'user': user.to_dict()}), 200
    
    except Exception as e:
        logger.error(f"Login error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/predictions/<int:user_id>', methods=['GET'])
def get_predictions(user_id):
    """Get prediction history for a user"""
    try:
        predictions = Prediction.query.filter_by(user_id=user_id).order_by(Prediction.created_at.desc()).all()
        return jsonify({'predictions': [p.to_dict() for p in predictions]}), 200
    except Exception as e:
        logger.error(f"Error fetching predictions: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/predictions', methods=['POST'])
def save_prediction():
    """Save a prediction to database"""
    try:
        data = request.get_json()
        
        prediction = Prediction(
            user_id=data.get('user_id'),
            disease_name=data.get('disease_name'),
            confidence=data.get('confidence'),
            image_path=data.get('image_path'),
            weather_data=data.get('weather_data'),
            advice=data.get('advice')
        )
        db.session.add(prediction)
        db.session.commit()
        
        logger.info(f"Prediction saved: {data.get('disease_name')} ({data.get('confidence')})")
        return jsonify({'message': 'Prediction saved', 'prediction': prediction.to_dict()}), 201
    
    except Exception as e:
        db.session.rollback()
        logger.error(f"Error saving prediction: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/feedback/<int:user_id>', methods=['GET'])
def get_feedback(user_id):
    """Get feedback submitted by a user"""
    try:
        feedback = UserFeedback.query.filter_by(user_id=user_id).order_by(UserFeedback.created_at.desc()).all()
        return jsonify({'feedback': [f.to_dict() for f in feedback]}), 200
    except Exception as e:
        logger.error(f"Error fetching feedback: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/feedback', methods=['POST'])
def submit_feedback():
    """Submit farmer feedback"""
    try:
        data = request.get_json()
        
        feedback = UserFeedback(
            user_id=data.get('user_id'),
            disease=data.get('disease'),
            crop_type=data.get('crop_type'),
            location=data.get('location'),
            description=data.get('description'),
            remedy=data.get('remedy'),
            image_path=data.get('image_path')
        )
        db.session.add(feedback)
        db.session.commit()
        
        logger.info(f"Feedback submitted for {data.get('disease')}")
        return jsonify({'message': 'Feedback submitted successfully', 'feedback': feedback.to_dict()}), 201
    
    except Exception as e:
        db.session.rollback()
        logger.error(f"Error submitting feedback: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/all-feedback', methods=['GET'])
def get_all_feedback():
    """Get all feedback from all users (for community insights)"""
    try:
        limit = request.args.get('limit', 50, type=int)
        feedback = UserFeedback.query.order_by(UserFeedback.created_at.desc()).limit(limit).all()
        return jsonify({'feedback': [f.to_dict() for f in feedback]}), 200
    except Exception as e:
        logger.error(f"Error fetching all feedback: {str(e)}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    try:
        print("Starting Flask application...")
        print("Current working directory:", os.getcwd())
        print("Python version:", sys.version)
        print("TensorFlow version:", tf.__version__)
        
        # Test if we can create a basic Flask app
        test_app = Flask('test')
        print("Basic Flask app created successfully")
        
        port = int(os.getenv('PORT', 5000))
        print(f"Starting Flask application on port {port}...")
        
        # Try to run the app with more verbose output
        app.run(
            debug=True,
            host='127.0.0.1',  # Changed from all addresses to localhost
            port=port,
            use_reloader=False  # Disable reloader to avoid duplicate output
        )
    except Exception as e:
        print(f"Failed to start Flask application: {str(e)}")
        print("Full error:", traceback.format_exc())
        logger.error(f"Failed to start Flask application: {str(e)}", exc_info=True)
        sys.exit(1) 