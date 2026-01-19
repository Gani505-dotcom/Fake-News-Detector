import pandas as pd
import numpy as np
import re
import string
import joblib
import requests
from bs4 import BeautifulSoup
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

# ========== TEXT CLEANING FUNCTION (FROM PREVIOUS CODE) ==========
def clean_text(text):
    """Clean and preprocess text data"""
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text

# ========== ADVANCED FAKE NEWS DETECTOR ==========
class AdvancedFakeNewsDetector:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 3))
        self.model = LogisticRegression(max_iter=1000)
        # Note: transformers pipeline requires installation and can be heavy
        # Using TextBlob for sentiment as alternative
        # self.sentiment_analyzer = pipeline("sentiment-analysis")
        
    def extract_linguistic_features(self, text):
        """Extract advanced linguistic features"""
        blob = TextBlob(text)
        
        features = {
            'subjectivity': blob.sentiment.subjectivity,
            'polarity': blob.sentiment.polarity,
            'word_count': len(text.split()),
            'char_count': len(text),
            'avg_word_length': np.mean([len(word) for word in text.split()]) if text.split() else 0,
            'exclamation_density': text.count('!') / len(text.split()) if len(text.split()) > 0 else 0,
            'question_density': text.count('?') / len(text.split()) if len(text.split()) > 0 else 0,
            'capital_ratio': sum(1 for c in text if c.isupper()) / len(text) if len(text) > 0 else 0,
            'digit_ratio': sum(1 for c in text if c.isdigit()) / len(text) if len(text) > 0 else 0,
            'url_count': len(re.findall(r'https?://\S+', text)),
            'has_breaking': 1 if 'breaking' in text.lower() else 0,
            'has_exclusive': 1 if 'exclusive' in text.lower() else 0,
        }
        
        return features
    
    def check_source_credibility(self, source_url):
        """Check credibility of news source (simplified)"""
        if not source_url:
            return 0.5  # Neutral if no source provided
            
        credible_sources = [
            'reuters.com', 'apnews.com', 'bbc.com', 'npr.org',
            'nytimes.com', 'washingtonpost.com', 'wsj.com'
        ]
        
        for credible in credible_sources:
            if credible in source_url.lower():
                return 0.9  # High credibility
        
        return 0.3  # Low credibility by default
    
    def analyze_headline_patterns(self, headline):
        """Analyze headline patterns common in fake news"""
        if not headline:
            return {
                'all_caps_ratio': 0,
                'ends_with_exclamation': 0,
                'starts_with_breaking': 0,
                'contains_numbers': 0,
                'emotional_words': 0
            }
            
        patterns = {
            'all_caps_ratio': sum(1 for c in headline if c.isupper()) / len(headline) if len(headline) > 0 else 0,
            'ends_with_exclamation': 1 if headline.endswith('!') else 0,
            'starts_with_breaking': 1 if headline.lower().startswith('breaking') else 0,
            'contains_numbers': 1 if any(char.isdigit() for char in headline) else 0,
            'emotional_words': self.count_emotional_words(headline),
        }
        return patterns
    
    def count_emotional_words(self, text):
        """Count emotional/sensational words"""
        emotional_words = [
            'shocking', 'amazing', 'unbelievable', 'horrifying',
            'astounding', 'outrageous', 'mind-blowing', 'explosive',
            'secret', 'leaked', 'exposed', 'cover-up'
        ]
        
        count = 0
        text_lower = text.lower()
        for word in emotional_words:
            count += text_lower.count(word)
        
        return count
    
    def train_model(self, texts, labels):
        """Train the model with sample data"""
        cleaned_texts = [clean_text(text) for text in texts]
        X = self.vectorizer.fit_transform(cleaned_texts)
        self.model.fit(X, labels)
        print("Model trained successfully!")
    
    def ensemble_prediction(self, text, source_url=None):
        """Make prediction using ensemble of features"""
        # Clean and vectorize text
        cleaned_text = clean_text(text)
        
        # Check if vectorizer is fitted
        if not hasattr(self.vectorizer, 'vocabulary_'):
            raise ValueError("Model not trained. Call train_model() first or load a pre-trained model.")
        
        vectorized = self.vectorizer.transform([cleaned_text])
        
        # Get ML prediction (probability of being fake)
        if hasattr(self.model, "predict_proba"):
            ml_prediction = self.model.predict_proba(vectorized)[0][1]
        else:
            # For models without predict_proba
            ml_prediction = self.model.predict(vectorized)[0]
        
        # Linguistic features
        linguistic_features = self.extract_linguistic_features(text)
        headline_patterns = self.analyze_headline_patterns(text)
        
        # Source credibility
        source_score = self.check_source_credibility(source_url)
        
        # Combine scores (weighted average)
        weights = {
            'ml': 0.4,
            'linguistic': 0.3,
            'headline': 0.2,
            'source': 0.1
        }
        
        # Calculate linguistic score
        linguistic_score = (
            linguistic_features['subjectivity'] * 0.4 +
            (abs(linguistic_features['polarity']) > 0.5) * 0.3 +
            (linguistic_features['exclamation_density'] > 0.1) * 0.3
        )
        
        # Calculate headline score
        headline_score = (
            headline_patterns['all_caps_ratio'] * 0.4 +
            headline_patterns['ends_with_exclamation'] * 0.3 +
            (headline_patterns['emotional_words'] > 0) * 0.3
        )
        
        # Final score (normalize to 0-1)
        final_score = (
            ml_prediction * weights['ml'] +
            linguistic_score * weights['linguistic'] +
            headline_score * weights['headline'] +
            source_score * weights['source']
        )
        
        # Ensure score is between 0 and 1
        final_score = max(0, min(1, final_score))
        
        return {
            'is_fake': final_score > 0.6,
            'confidence': final_score,
            'breakdown': {
                'ml_score': float(ml_prediction),
                'linguistic_score': float(linguistic_score),
                'headline_score': float(headline_score),
                'source_score': float(source_score)
            }
        }
    
    def save_model(self, path='advanced_fake_news_detector.pkl'):
        """Save the trained model"""
        joblib.dump({
            'vectorizer': self.vectorizer,
            'model': self.model
        }, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path='advanced_fake_news_detector.pkl'):
        """Load a trained model"""
        try:
            data = joblib.load(path)
            self.vectorizer = data['vectorizer']
            self.model = data['model']
            print(f"Model loaded from {path}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

# ========== WEB SCRAPER FOR REAL-TIME CHECKING ==========
class NewsVerifier:
    def __init__(self):
        self.detector = AdvancedFakeNewsDetector()
        
    def verify_url(self, url):
        """Verify news from a URL"""
        try:
            # Fetch webpage with headers to avoid blocking
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, timeout=10, headers=headers)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract headline (try multiple tags)
            headline = ""
            for tag in ['h1', 'h2', 'title']:
                element = soup.find(tag)
                if element:
                    headline = element.get_text().strip()
                    break
            
            # Extract main content (simplified)
            paragraphs = soup.find_all('p')
            content = ' '.join([p.get_text().strip() for p in paragraphs[:10]])
            
            # Combine headline and content
            full_text = f"{headline} {content}".strip()
            
            # Make prediction
            result = self.detector.ensemble_prediction(
                text=full_text,
                source_url=url
            )
            
            return {
                'url': url,
                'headline': headline[:100] + "..." if len(headline) > 100 else headline,
                'verdict': 'FAKE' if result['is_fake'] else 'REAL',
                'confidence': f"{result['confidence']:.2%}",
                'details': result['breakdown']
            }
            
        except requests.exceptions.RequestException as e:
            return {'error': f"Network error: {str(e)}", 'url': url}
        except Exception as e:
            return {'error': f"Error: {str(e)}", 'url': url}

# ========== SAMPLE DATA FOR TRAINING ==========
def create_sample_training_data():
    """Create sample data to train the advanced detector"""
    texts = [
        'Breaking: Scientists discover cure for cancer! Clinical trials show 100% success rate.',
        'President signs new law increasing minimum wage to $20 per hour nationwide.',
        'NASA confirms alien life found on Mars. Official announcement tomorrow.',
        'New study shows drinking coffee reduces risk of heart disease by 40%.',
        '5G technology causes COVID-19 according to leaked government documents.',
        'Eating garlic daily prevents all viral infections, doctors confirm.',
        'Stock market reaches all-time high as economy shows strong recovery.',
        'Moon landing was faked: New evidence reveals Hollywood studio used.',
        'Regular exercise shown to improve mental health and cognitive function.',
        'Vaccines contain microchips for population tracking, whistleblower claims.',
        'BREAKING! Doctors reveal SECRET CURE for cancer that BIG PHARMA doesn\'t want you to know!',
        'Study shows moderate exercise improves cardiovascular health in older adults.',
        'SHOCKING: Government hiding truth about aliens for decades!',
        'Annual rainfall increases by 2% due to climate change, reports show.',
        'UNBELIEVABLE: One simple trick to lose weight without exercise!'
    ]
    
    labels = [1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1]  # 1=Fake, 0=Real
    
    return texts, labels

# ========== USAGE EXAMPLE ==========
def example_usage():
    print("Fake News Detection System - Advanced Version")
    print("="*50)
    
    # Create and train the detector
    detector = AdvancedFakeNewsDetector()
    
    # Train with sample data
    print("\nTraining model with sample data...")
    texts, labels = create_sample_training_data()
    detector.train_model(texts, labels)
    
    # Example news for analysis
    fake_news = "BREAKING! Doctors reveal SECRET CURE for cancer that BIG PHARMA doesn't want you to know!"
    real_news = "Study shows moderate exercise improves cardiovascular health in older adults."
    
    print("\nAnalyzing News Headlines:")
    print("-"*30)
    
    for i, news in enumerate([fake_news, real_news]):
        result = detector.ensemble_prediction(news)
        verdict = "FAKE" if result['is_fake'] else "REAL"
        print(f"\nExample {i+1}:")
        print(f"Headline: {news[:80]}...")
        print(f"Verdict: {verdict}")
        print(f"Confidence: {result['confidence']:.2%}")
        print("Score Breakdown:")
        for key, value in result['breakdown'].items():
            print(f"  {key}: {value:.4f}")
    
    # Save the trained model
    detector.save_model()
    
    # Test URL verification (commented as it requires actual URLs)
    print("\n" + "="*50)
    print("URL Verification Test (requires actual URLs)")
    print("="*50)
    
    # Uncomment to test with actual URLs
    # verifier = NewsVerifier()
    # urls_to_check = [
    #     'https://www.reuters.com/article/us-health/',
    #     'https://example-fake-news-site.com/shocking-news'
    # ]
    # 
    # for url in urls_to_check:
    #     result = verifier.verify_url(url)
    #     print(f"\nURL: {result.get('url')}")
    #     print(f"Headline: {result.get('headline', 'N/A')}")
    #     print(f"Verdict: {result.get('verdict', 'ERROR')}")
    #     print(f"Confidence: {result.get('confidence', 'N/A')}")

# ========== MAIN EXECUTION ==========
def main():
    """Main function to run the advanced detector"""
    example_usage()

# Run if executed directly
if __name__ == "__main__":
    main()