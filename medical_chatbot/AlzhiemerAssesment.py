import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import time
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Tuple, Optional
import re

# Configure page
st.set_page_config(
    page_title="Alzheimer's Detection Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #2E86AB;
        margin-bottom: 30px;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
    .user-message {
        background-color: #E3F2FD;
        margin-left: 20%;
    }
    .bot-message {
        background-color: #F5F5F5;
        margin-right: 20%;
    }
    .assessment-card {
        background-color: #F8F9FA;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #2E86AB;
        margin: 1rem 0;
    }
    .score-high { color: #d32f2f; font-weight: bold; }
    .score-medium { color: #f57c00; font-weight: bold; }
    .score-low { color: #388e3c; font-weight: bold; }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 15px;
        margin: 10px 0;
    }
    .chat-container {
        height: 400px;
        overflow-y: auto;
        border: 1px solid #ddd;
        padding: 10px;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

class AlzheimersChatbot:
    def __init__(self):
        self.assessment_modules = {
            'memory': MemoryAssessment(),
            'language': LanguageAssessment(),
            'orientation': OrientationAssessment(),
            'attention': AttentionAssessment(),
            'executive': ExecutiveFunctionAssessment()
        }
        
        # Initialize session state variables
        self._init_session_state()
        
    def _init_session_state(self):
        """Initialize all session state variables"""
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        if 'current_assessment' not in st.session_state:
            st.session_state.current_assessment = None
        if 'current_question_idx' not in st.session_state:
            st.session_state.current_question_idx = 0
        if 'assessment_scores' not in st.session_state:
            st.session_state.assessment_scores = {}
        if 'user_responses' not in st.session_state:
            st.session_state.user_responses = {}
        if 'assessment_complete' not in st.session_state:
            st.session_state.assessment_complete = False
        if 'waiting_for_delayed_recall' not in st.session_state:
            st.session_state.waiting_for_delayed_recall = False
        if 'word_recall_time' not in st.session_state:
            st.session_state.word_recall_time = None

    def add_message(self, message: str, is_user: bool = False):
        """Add message to chat history"""
        timestamp = datetime.now().strftime("%H:%M")
        st.session_state.chat_history.append({
            'message': message,
            'is_user': is_user,
            'timestamp': timestamp
        })

    def display_chat_history(self):
        """Display chat messages"""
        for chat in st.session_state.chat_history:
            message_class = "user-message" if chat['is_user'] else "bot-message"
            sender = "You" if chat['is_user'] else "Assistant"
            
            st.markdown(f"""
            <div class="chat-message {message_class}">
                <strong>{sender}</strong> <small>({chat['timestamp']})</small>
                <div style="margin-top: 5px;">{chat['message']}</div>
            </div>
            """, unsafe_allow_html=True)

    def calculate_overall_risk(self) -> Tuple[float, str, str]:
        """Calculate overall Alzheimer's risk based on assessment scores"""
        if not st.session_state.assessment_scores:
            return 0.0, "No assessment completed", "Continue with assessment"
        
        # Weight different assessment types based on clinical importance
        weights = {
            'memory': 0.35,      # Most important for early detection
            'language': 0.20,    # Important for semantic memory
            'orientation': 0.15, # Basic cognitive function
            'attention': 0.15,   # Working memory
            'executive': 0.15    # Complex cognitive tasks
        }
        
        total_score = 0
        total_weight = 0
        
        for assessment_type, score in st.session_state.assessment_scores.items():
            if assessment_type in weights:
                # Convert to risk score (0-100, where higher = more risk)
                risk_score = score if isinstance(score, (int, float)) else 0
                total_score += risk_score * weights[assessment_type]
                total_weight += weights[assessment_type]
        
        if total_weight == 0:
            return 0.0, "No valid assessments", "Continue with assessment"
        
        overall_score = total_score / total_weight
        
        # Determine risk level and interpretation
        if overall_score >= 65:
            risk_level = "High Risk"
            interpretation = "Results suggest significant cognitive concerns. Immediate medical consultation recommended."
        elif overall_score >= 35:
            risk_level = "Moderate Risk"
            interpretation = "Results indicate some cognitive concerns. Follow-up assessment recommended."
        else:
            risk_level = "Low Risk"
            interpretation = "Results suggest normal cognitive function. Continue regular monitoring."
        
        return overall_score, risk_level, interpretation

    def generate_recommendations(self, risk_level: str) -> List[str]:
        """Generate evidence-based recommendations"""
        if risk_level == "High Risk":
            return [
                "🏥 Consult with a neurologist or geriatrician within 2 weeks",
                "🧠 Request comprehensive neuropsychological testing",
                "📋 Consider brain imaging (MRI) to rule out other conditions",
                "👥 Discuss concerns with family members or caregivers",
                "📝 Keep a daily cognitive and mood journal",
                "💊 Review all medications with healthcare provider",
                "🏠 Ensure home safety modifications if needed"
            ]
        elif risk_level == "Moderate Risk":
            return [
                "📅 Schedule follow-up cognitive assessment in 6 months",
                "🧩 Engage in cognitively stimulating activities daily",
                "👥 Maintain active social connections",
                "🥗 Follow Mediterranean or MIND diet",
                "🏃 Exercise regularly (150 minutes/week minimum)",
                "😴 Prioritize quality sleep (7-9 hours nightly)",
                "📊 Monitor symptoms and track changes"
            ]
        else:
            return [
                "✅ Continue regular health check-ups",
                "🧠 Keep challenging your brain with new activities",
                "👥 Stay socially engaged",
                "🏃 Maintain physical activity",
                "📚 Continue lifelong learning",
                "🧘 Practice stress management",
                "🔄 Re-assess annually or if concerns arise"
            ]

class MemoryAssessment:
    def __init__(self):
        self.questions = [
            {
                'id': 'recent_memory',
                'question': 'Can you tell me what you had for breakfast this morning? Please be as specific as possible.',
                'type': 'recent_memory',
                'weight': 0.3
            },
            {
                'id': 'word_recall_immediate',
                'question': 'I will give you three words to remember. Please repeat them back to me now: APPLE, PENNY, TABLE',
                'type': 'immediate_recall',
                'target_words': ['apple', 'penny', 'table'],
                'weight': 0.2
            },
            {
                'id': 'personal_memory',
                'question': 'Can you tell me the name of your elementary school or your first job?',
                'type': 'remote_memory',
                'weight': 0.2
            },
            {
                'id': 'word_recall_delayed',
                'question': 'Can you remember the three words I asked you to remember earlier? (APPLE, PENNY, TABLE)',
                'type': 'delayed_recall',
                'target_words': ['apple', 'penny', 'table'],
                'weight': 0.3
            }
        ]
        
    def score_response(self, question_id: str, response: str) -> int:
        """Score individual responses (0-100, higher = more concerning)"""
        if not response or len(response.strip()) < 2:
            return 85
            
        response_lower = response.lower().strip()
        
        if question_id == 'recent_memory':
            # Look for specific details
            if any(word in response_lower for word in ['nothing', "don't remember", 'forgot', 'skip']):
                return 80
            elif len(response_lower) < 15:  # Very vague
                return 60
            elif any(food in response_lower for food in ['coffee', 'tea', 'cereal', 'toast', 'eggs', 'fruit', 'yogurt', 'oatmeal']):
                return 10  # Specific food mentioned
            else:
                return 30
                
        elif question_id in ['word_recall_immediate', 'word_recall_delayed']:
            target_words = ['apple', 'penny', 'table']
            # Use more sophisticated matching
            recalled_count = 0
            for word in target_words:
                if word in response_lower or any(similar in response_lower for similar in [word[:-1], word + 's']):
                    recalled_count += 1
            
            if recalled_count == 3:
                return 0
            elif recalled_count == 2:
                return 25
            elif recalled_count == 1:
                return 55
            else:
                return 85
                
        elif question_id == 'personal_memory':
            if any(phrase in response_lower for phrase in ["don't remember", 'forgot', 'not sure', 'no idea']):
                return 75
            elif len(response_lower) < 10:
                return 60
            else:
                return 15
                
        return 50

class LanguageAssessment:
    def __init__(self):
        self.questions = [
            {
                'id': 'category_fluency',
                'question': 'Please name as many animals as you can. You have one minute. Just list them separated by commas.',
                'type': 'fluency',
                'category': 'animals',
                'weight': 0.3
            },
            {
                'id': 'naming_task',
                'question': 'What do you call the tool used to cut paper?',
                'type': 'naming',
                'expected_answers': ['scissors', 'scissor'],
                'weight': 0.2
            },
            {
                'id': 'comprehension',
                'question': 'Complete this common saying: "A bird in the hand is worth..."',
                'type': 'comprehension',
                'expected_answers': ['two in the bush', '2 in the bush'],
                'weight': 0.2
            },
            {
                'id': 'repetition',
                'question': 'Please repeat this phrase exactly: "No ifs, ands, or buts about it"',
                'type': 'repetition',
                'target_phrase': 'no ifs ands or buts about it',
                'weight': 0.3
            }
        ]
    
    def score_response(self, question_id: str, response: str) -> int:
        if not response or len(response.strip()) < 2:
            return 80
            
        response_lower = response.lower().strip()
        
        if question_id == 'category_fluency':
            # Common animals list for checking
            animals = ['dog', 'cat', 'bird', 'fish', 'horse', 'cow', 'pig', 'sheep', 'goat', 
                      'chicken', 'duck', 'rabbit', 'mouse', 'elephant', 'lion', 'tiger', 
                      'bear', 'deer', 'fox', 'wolf', 'monkey', 'zebra', 'giraffe']
            
            # Count unique animals mentioned
            unique_animals = set()
            for animal in animals:
                if animal in response_lower:
                    unique_animals.add(animal)
            
            # Also check for plural forms
            for animal in animals:
                if animal + 's' in response_lower:
                    unique_animals.add(animal)
            
            count = len(unique_animals)
            if count >= 12:
                return 0
            elif count >= 8:
                return 20
            elif count >= 5:
                return 40
            elif count >= 3:
                return 60
            else:
                return 80
                
        elif question_id == 'naming_task':
            if any(word in response_lower for word in ['scissors', 'scissor']):
                return 0
            elif any(word in response_lower for word in ['cut', 'blade', 'sharp', 'shear']):
                return 35
            else:
                return 75
                
        elif question_id == 'comprehension':
            if 'two in the bush' in response_lower or '2 in the bush' in response_lower:
                return 0
            elif 'bush' in response_lower:
                return 25
            else:
                return 65
                
        elif question_id == 'repetition':
            # Check for key components
            target_words = ['no', 'ifs', 'ands', 'buts']
            matched_words = sum(1 for word in target_words if word in response_lower)
            
            if matched_words == 4:
                return 0
            elif matched_words == 3:
                return 25
            elif matched_words >= 2:
                return 50
            else:
                return 75
                
        return 50

class OrientationAssessment:
    def __init__(self):
        current_date = datetime.now()
        self.questions = [
            {
                'id': 'current_date',
                'question': f'What is today\'s date? Please include the day, month, and year.',
                'type': 'temporal',
                'weight': 0.3
            },
            {
                'id': 'day_of_week',
                'question': 'What day of the week is it today?',
                'type': 'temporal',
                'weight': 0.2
            },
            {
                'id': 'current_season',
                'question': 'What season is it currently?',
                'type': 'temporal',
                'weight': 0.2
            },
            {
                'id': 'location',
                'question': 'Can you tell me what city and country you are currently in?',
                'type': 'spatial',
                'weight': 0.3
            }
        ]
    
    def get_current_season(self):
        month = datetime.now().month
        if month in [12, 1, 2]:
            return 'winter'
        elif month in [3, 4, 5]:
            return 'spring'
        elif month in [6, 7, 8]:
            return 'summer'
        else:
            return 'fall'
    
    def score_response(self, question_id: str, response: str) -> int:
        if not response or len(response.strip()) < 2:
            return 80
            
        response_lower = response.lower().strip()
        current_date = datetime.now()
        
        if question_id == 'current_date':
            # Check for day, month, year
            day_correct = str(current_date.day) in response or str(current_date.day).zfill(2) in response
            month_correct = (str(current_date.month) in response or 
                           current_date.strftime("%B").lower() in response_lower or
                           current_date.strftime("%b").lower() in response_lower)
            year_correct = str(current_date.year) in response
            
            correct_components = sum([day_correct, month_correct, year_correct])
            if correct_components == 3:
                return 0
            elif correct_components == 2:
                return 25
            elif correct_components == 1:
                return 50
            else:
                return 80
                
        elif question_id == 'day_of_week':
            current_day = current_date.strftime("%A").lower()
            if current_day in response_lower:
                return 0
            else:
                return 70
                
        elif question_id == 'current_season':
            current_season = self.get_current_season()
            if current_season in response_lower:
                return 0
            else:
                return 60
                
        elif question_id == 'location':
            if len(response_lower) < 5:
                return 70
            # Basic check for city/country mention
            elif any(word in response_lower for word in ['city', 'country', 'state', 'province']):
                return 20
            else:
                return 35
                
        return 50

class AttentionAssessment:
    def __init__(self):
        self.questions = [
            {
                'id': 'digit_span',
                'question': 'I will give you a sequence of numbers. Please repeat them back to me in the same order: 2, 7, 1, 8, 3',
                'type': 'digit_span',
                'sequence': [2, 7, 1, 8, 3],
                'weight': 0.3
            },
            {
                'id': 'serial_sevens',
                'question': 'Starting from 100, subtract 7, then keep subtracting 7 from each answer. Give me the first 5 results.',
                'type': 'calculation',
                'expected': [93, 86, 79, 72, 65],
                'weight': 0.4
            },
            {
                'id': 'attention_vigilance',
                'question': 'I will say a series of letters. Count how many times you hear the letter "A": D-A-B-A-C-A-F-A-G-H-A',
                'type': 'vigilance',
                'target_count': 5,
                'weight': 0.3
            }
        ]
    
    def score_response(self, question_id: str, response: str) -> int:
        if not response or len(response.strip()) < 1:
            return 85
            
        response_lower = response.lower().strip()
        
        if question_id == 'digit_span':
            # Check for correct sequence
            target_numbers = ['2', '7', '1', '8', '3']
            response_numbers = re.findall(r'\d', response)
            
            if response_numbers == target_numbers:
                return 0
            else:
                # Partial credit for correct digits in any order
                correct_count = sum(1 for num in target_numbers if num in response_numbers)
                if correct_count >= 4:
                    return 20
                elif correct_count >= 3:
                    return 40
                elif correct_count >= 2:
                    return 60
                else:
                    return 80
                    
        elif question_id == 'serial_sevens':
            expected = [93, 86, 79, 72, 65]
            found_numbers = re.findall(r'\d+', response)
            
            correct_count = 0
            for exp_num in expected:
                if str(exp_num) in found_numbers:
                    correct_count += 1
            
            if correct_count >= 4:
                return 0
            elif correct_count >= 3:
                return 25
            elif correct_count >= 2:
                return 50
            elif correct_count >= 1:
                return 70
            else:
                return 85
                
        elif question_id == 'attention_vigilance':
            # Look for the number 5 or "five"
            if '5' in response or 'five' in response_lower:
                return 0
            elif '4' in response or 'four' in response_lower:
                return 25
            elif '3' in response or 'three' in response_lower:
                return 50
            else:
                return 75
                
        return 50

class ExecutiveFunctionAssessment:
    def __init__(self):
        self.questions = [
            {
                'id': 'planning',
                'question': 'If you were planning a birthday party for 10 people, what steps would you take? Please list at least 5 steps.',
                'type': 'planning',
                'weight': 0.3
            },
            {
                'id': 'problem_solving',
                'question': 'If you were locked out of your house and your phone was dead, what would you do? Give me at least 3 different solutions.',
                'type': 'problem_solving',
                'weight': 0.3
            },
            {
                'id': 'abstraction',
                'question': 'How are a banana and an orange alike? What do they have in common?',
                'type': 'abstraction',
                'weight': 0.2
            },
            {
                'id': 'inhibition',
                'question': 'Name the COLOR of the ink, not the word itself: The word "RED" written in blue ink, the word "BLUE" written in green ink, the word "GREEN" written in red ink.',
                'type': 'inhibition',
                'expected_colors': ['blue', 'green', 'red'],
                'weight': 0.2
            }
        ]
    
    def score_response(self, question_id: str, response: str) -> int:
        if not response or len(response.strip()) < 3:
            return 80
            
        response_lower = response.lower().strip()
        
        if question_id == 'planning':
            planning_indicators = ['invite', 'guest', 'food', 'cake', 'decorat', 'clean', 'shop', 'buy', 'prepare', 'cook', 'plan', 'menu', 'music', 'game']
            
            # Count planning-related concepts
            concept_count = sum(1 for indicator in planning_indicators if indicator in response_lower)
            
            if concept_count >= 5:
                return 0
            elif concept_count >= 4:
                return 20
            elif concept_count >= 3:
                return 40
            elif concept_count >= 2:
                return 60
            else:
                return 80
                
        elif question_id == 'problem_solving':
            solutions = ['neighbor', 'friend', 'family', 'locksmith', 'window', 'key', 'spare', 'hide', 'call', 'help', 'break', 'climb', 'police', 'emergency']
            
            solution_count = sum(1 for solution in solutions if solution in response_lower)
            
            if solution_count >= 3:
                return 0
            elif solution_count >= 2:
                return 30
            elif solution_count >= 1:
                return 60
            else:
                return 80
                
        elif question_id == 'abstraction':
            if 'fruit' in response_lower:
                return 0
            elif any(word in response_lower for word in ['food', 'eat', 'sweet', 'grow', 'tree', 'healthy', 'vitamin']):
                return 25
            elif any(word in response_lower for word in ['round', 'color', 'peel', 'juice']):
                return 40
            else:
                return 70
                
        elif question_id == 'inhibition':
            # Check for correct color identification
            correct_colors = ['blue', 'green', 'red']
            identified_colors = [color for color in correct_colors if color in response_lower]
            
            if len(identified_colors) == 3:
                return 0
            elif len(identified_colors) == 2:
                return 30
            elif len(identified_colors) == 1:
                return 60
            else:
                return 80
                
        return 50

def main():
    st.markdown("<h1 class='main-header'>🧠 Alzheimer's Detection Chatbot</h1>", unsafe_allow_html=True)
    
    # Initialize chatbot
    chatbot = AlzheimersChatbot()
    
    # Sidebar
    with st.sidebar:
        st.header("Assessment Progress")
        
        # Show progress
        completed_assessments = len([k for k in st.session_state.assessment_scores.keys() 
                                   if k in chatbot.assessment_modules.keys()])
        total_assessments = len(chatbot.assessment_modules)
        progress = completed_assessments / total_assessments if total_assessments > 0 else 0
        
        st.progress(progress)
        st.write(f"Completed: {completed_assessments}/{total_assessments}")
        
        # Assessment modules
        st.subheader("Assessment Modules")
        for module_name in chatbot.assessment_modules.keys():
            status = "✅" if module_name in st.session_state.assessment_scores else "⏳"
            st.write(f"{status} {module_name.title()} Assessment")
        
        # Reset button
        if st.button("🔄 Reset Assessment"):
            for key in ['chat_history', 'current_assessment', 'current_question_idx', 
                       'assessment_scores', 'user_responses', 'assessment_complete']:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()
        
        # Disclaimer
        st.markdown("---")
        st.markdown("""
        <div class="warning-box">
        <strong>⚠️ Important Disclaimer:</strong><br>
        This tool is for educational and screening purposes only. It should not replace professional medical diagnosis. 
        Please consult a healthcare provider for proper evaluation and diagnosis.
        </div>
        """, unsafe_allow_html=True)

    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Assessment Interface")
        
        # Chat history container
        with st.container():
            st.markdown('<div class="chat-container">', unsafe_allow_html=True)
            chatbot.display_chat_history()
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Start assessment button
        if not st.session_state.chat_history:
            if st.button("🚀 Start Cognitive Assessment", type="primary", use_container_width=True):
                welcome_msg = """Welcome to the Cognitive Assessment Tool! 

This comprehensive evaluation will assess five key areas of cognitive function:
• **Memory**: Recent and remote memory recall
• **Language**: Verbal fluency and comprehension  
• **Orientation**: Time and place awareness
• **Attention**: Concentration and focus
• **Executive Function**: Planning and problem-solving

The assessment takes approximately 15-20 minutes to complete. Each question is designed to evaluate specific cognitive abilities.

**Important**: Please answer all questions to the best of your ability. There are no right or wrong answers, just respond naturally.

Ready to begin? Let's start with the memory assessment."""
                
                chatbot.add_message(welcome_msg)
                st.session_state.current_assessment = 'memory'
                st.session_state.current_question_idx = 0
                
                # Ask first question
                first_question = chatbot.assessment_modules['memory'].questions[0]['question']
                chatbot.add_message(first_question)
                st.rerun()
        
        # User input area
        if st.session_state.chat_history and not st.session_state.assessment_complete:
            with st.form("user_input_form", clear_on_submit=True):
                user_input = st.text_area("Your response:", height=100, placeholder="Type your answer here...")
                col1_btn, col2_btn = st.columns(2)
                
                with col1_btn:
                    submit_btn = st.form_submit_button("Send Response", type="primary", use_container_width=True)
                
                with col2_btn:
                    skip_btn = st.form_submit_button("Skip Question", use_container_width=True)
                
                if submit_btn and user_input.strip():
                    chatbot.add_message(user_input, is_user=True)
                    process_assessment_response(chatbot, user_input)
                    st.rerun()
                
                if skip_btn:
                    chatbot.add_message("(Question skipped)", is_user=True)
                    process_assessment_response(chatbot, "skipped")
                    st.rerun()

    with col2:
        st.header("Assessment Results")
        
        if st.session_state.assessment_scores:
            # Display individual scores
            for assessment_type, score in st.session_state.assessment_scores.items():
                if assessment_type in chatbot.assessment_modules:
                    score_value = score if isinstance(score, (int, float)) else 0
                    if score_value >= 60:
                        score_class = "score-high"
                        interpretation = "Concerning"
                    elif score_value >= 30:
                        score_class = "score-medium"
                        interpretation = "Moderate"
                    else:
                        score_class = "score-low"
                        interpretation = "Normal"

                    st.markdown(f"""
                    <div class="assessment-card">
                        <h4>{assessment_type.title()} Assessment</h4>
                        <p class="{score_class}">Score: {score_value:.1f}/100</p>
                        <p style="font-size: 0.9em; color: #666;">({interpretation})</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Overall assessment
            if completed_assessments == total_assessments:
                overall_score, risk_level, interpretation = chatbot.calculate_overall_risk()
                if overall_score >= 60:
                    score_class = "score-high"
                elif overall_score >= 30:
                    score_class = "score-medium"
                else:
                    score_class = "score-low"
                
                st.markdown(f"""
                <div class="assessment-card" style="border-left-color: #d32f2f;">
                    <h3>🎯 Overall Assessment</h3>
                    <p class="{score_class}">Risk Level: {risk_level}</p>
                    <p class="{score_class}">Overall Score: {overall_score:.1f}/100</p>
                    <p style="font-size: 0.9em; margin-top: 10px;">{interpretation}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Recommendations
                st.subheader("📋 Recommendations")
                recommendations = chatbot.generate_recommendations(risk_level)
                for rec in recommendations:
                    st.write(f"• {rec}")
                
                # Generate report button
                if st.button("📊 Generate Detailed Report", use_container_width=True):
                    show_detailed_analysis(chatbot)
        
        else:
            st.info("Complete the assessment to see your results here.")
            
            # Progress indicator
            if st.session_state.current_assessment:
                current_module = chatbot.assessment_modules[st.session_state.current_assessment]
                progress_text = f"Current: {st.session_state.current_assessment.title()} Assessment"
                question_progress = f"Question {st.session_state.current_question_idx + 1}/{len(current_module.questions)}"
                st.write(f"**{progress_text}**")
                st.write(question_progress)

def process_assessment_response(chatbot, user_input):
    """Enhanced response processing with better flow control"""
    current_assessment = st.session_state.current_assessment
    current_question_idx = st.session_state.current_question_idx
    
    if not current_assessment:
        return
    
    # Get current module and question
    module = chatbot.assessment_modules[current_assessment]
    
    if current_question_idx >= len(module.questions):
        return
    
    current_question = module.questions[current_question_idx]
    
    # Initialize responses storage
    if current_assessment not in st.session_state.user_responses:
        st.session_state.user_responses[current_assessment] = []
    
    # Store response
    st.session_state.user_responses[current_assessment].append({
        'question_id': current_question['id'],
        'response': user_input,
        'timestamp': datetime.now().isoformat()
    })
    
    # Score the response
    if user_input.lower().strip() != "skipped":
        score = module.score_response(current_question['id'], user_input)
    else:
        score = 75  # Default score for skipped questions
    
    # Store score
    assessment_key = f"{current_assessment}_scores"
    if assessment_key not in st.session_state.assessment_scores:
        st.session_state.assessment_scores[assessment_key] = []
    st.session_state.assessment_scores[assessment_key].append(score)
    
    # Move to next question
    st.session_state.current_question_idx += 1
    
    # Check if current assessment is complete
    if st.session_state.current_question_idx >= len(module.questions):
        # Calculate final score for this assessment
        scores = st.session_state.assessment_scores[assessment_key]
        weights = [q.get('weight', 1.0) for q in module.questions]
        
        # Weighted average
        weighted_score = sum(s * w for s, w in zip(scores, weights)) / sum(weights)
        st.session_state.assessment_scores[current_assessment] = weighted_score
        
        # Move to next assessment
        assessment_order = ['memory', 'language', 'orientation', 'attention', 'executive']
        try:
            current_idx = assessment_order.index(current_assessment)
            
            if current_idx < len(assessment_order) - 1:
                next_assessment = assessment_order[current_idx + 1]
                st.session_state.current_assessment = next_assessment
                st.session_state.current_question_idx = 0
                
                # Add transition message
                transition_messages = {
                    'language': "Excellent! The memory assessment is complete. Now let's evaluate your language abilities.",
                    'orientation': "Great work! Language assessment finished. Next, we'll check your orientation to time and place.",
                    'attention': "Perfect! Orientation complete. Now let's test your attention and concentration abilities.",
                    'executive': "Almost there! One final section - let's assess your executive function and problem-solving skills."
                }
                
                chatbot.add_message(f"✅ {current_assessment.title()} assessment completed!")
                chatbot.add_message(transition_messages[next_assessment])
                
                # Ask first question of next assessment
                next_module = chatbot.assessment_modules[next_assessment]
                first_question = next_module.questions[0]['question']
                chatbot.add_message(first_question)
                
            else:
                # All assessments complete
                st.session_state.assessment_complete = True
                completion_message = """🎉 **Assessment Complete!**

Thank you for completing the comprehensive cognitive assessment. Your results have been calculated and are displayed in the results panel.

**What happens next?**
- Review your individual assessment scores
- Check your overall risk level and interpretation
- Read the personalized recommendations
- Consider sharing these results with your healthcare provider

**Remember**: This assessment is a screening tool and should not replace professional medical evaluation. If you have concerns about your cognitive health, please consult with a healthcare professional."""
                
                chatbot.add_message(completion_message)
                
        except ValueError:
            st.session_state.assessment_complete = True
    
    else:
        # Continue with next question in current assessment
        next_question = module.questions[st.session_state.current_question_idx]
        
        # Special handling for delayed recall in memory assessment
        if (current_assessment == 'memory' and 
            current_question['id'] == 'word_recall_immediate' and
            next_question['id'] == 'word_recall_delayed'):
            
            # Insert some questions before delayed recall
            personal_q_idx = next((i for i, q in enumerate(module.questions) 
                                 if q['id'] == 'personal_memory'), -1)
            if personal_q_idx != -1 and st.session_state.current_question_idx <= personal_q_idx:
                st.session_state.current_question_idx = personal_q_idx
                next_question = module.questions[personal_q_idx]
        
        chatbot.add_message(next_question['question'])

def show_detailed_analysis(chatbot):
    """Generate comprehensive analysis report"""
    st.subheader("📊 Detailed Cognitive Assessment Report")
    
    # Overall summary
    overall_score, risk_level, interpretation = chatbot.calculate_overall_risk()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Overall Score", f"{overall_score:.1f}/100")
    with col2:
        st.metric("Risk Level", risk_level)
    with col3:
        completed = len([k for k in st.session_state.assessment_scores.keys() 
                        if k in chatbot.assessment_modules.keys()])
        st.metric("Assessments Completed", f"{completed}/5")
    
    # Create visualizations
    st.subheader("📈 Score Breakdown")
    
    # Prepare data for visualization
    categories = []
    scores = []
    risk_levels = []
    
    for assessment_type in chatbot.assessment_modules.keys():
        if assessment_type in st.session_state.assessment_scores:
            score = st.session_state.assessment_scores[assessment_type]
            categories.append(assessment_type.title())
            scores.append(score)
            
            if score >= 60:
                risk_levels.append("High Risk")
            elif score >= 30:
                risk_levels.append("Moderate Risk")
            else:
                risk_levels.append("Low Risk")
    
    if categories and scores:
        # Radar chart
        fig_radar = go.Figure()
        
        fig_radar.add_trace(go.Scatterpolar(
            r=scores,
            theta=categories,
            fill='toself',
            name='Risk Scores',
            line_color='rgb(46, 134, 171)'
        ))
        
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100],
                    tickmode='linear',
                    tick0=0,
                    dtick=20
                )),
            showlegend=False,
            title="Cognitive Assessment Profile",
            height=400
        )
        
        st.plotly_chart(fig_radar, use_container_width=True)
        
        # Bar chart with color coding
        colors = ['#d32f2f' if score >= 60 else '#f57c00' if score >= 30 else '#388e3c' 
                 for score in scores]
        
        fig_bar = go.Figure(data=[
            go.Bar(x=categories, y=scores, marker_color=colors)
        ])
        
        fig_bar.update_layout(
            title="Risk Scores by Assessment Category",
            xaxis_title="Assessment Category",
            yaxis_title="Risk Score (0-100)",
            yaxis=dict(range=[0, 100]),
            height=400
        )
        
        st.plotly_chart(fig_bar, use_container_width=True)
        
        # Detailed breakdown table
        st.subheader("📋 Detailed Results")
        
        results_df = pd.DataFrame({
            'Assessment': categories,
            'Score': [f"{score:.1f}" for score in scores],
            'Risk Level': risk_levels,
            'Interpretation': [get_score_interpretation(score) for score in scores]
        })
        
        st.dataframe(results_df, use_container_width=True)
        
        # Response analysis
        if st.expander("🔍 Response Analysis"):
            for assessment_type in chatbot.assessment_modules.keys():
                if assessment_type in st.session_state.user_responses:
                    st.write(f"**{assessment_type.title()} Assessment Responses:**")
                    responses = st.session_state.user_responses[assessment_type]
                    for i, resp in enumerate(responses, 1):
                        st.write(f"{i}. {resp['response']}")
                    st.write("---")

def get_score_interpretation(score):
    """Get interpretation for individual scores"""
    if score >= 70:
        return "Significant concerns - Professional evaluation recommended"
    elif score >= 50:
        return "Moderate concerns - Monitor and follow up"
    elif score >= 30:
        return "Mild concerns - Consider lifestyle modifications"
    else:
        return "Normal range - Continue healthy habits"

if __name__ == "__main__":
    main()