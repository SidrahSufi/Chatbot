import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import time
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Tuple, Optional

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
        
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        if 'current_assessment' not in st.session_state:
            st.session_state.current_assessment = None
        if 'assessment_scores' not in st.session_state:
            st.session_state.assessment_scores = {}
        if 'user_responses' not in st.session_state:
            st.session_state.user_responses = {}
        if 'assessment_complete' not in st.session_state:
            st.session_state.assessment_complete = False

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

    def calculate_overall_risk(self) -> Tuple[float, str]:
        """Calculate overall Alzheimer's risk based on assessment scores"""
        if not st.session_state.assessment_scores:
            return 0.0, "No assessment completed"
        
        # Weight different assessment types
        weights = {
            'memory': 0.3,
            'language': 0.2,
            'orientation': 0.2,
            'attention': 0.15,
            'executive': 0.15
        }
        
        total_score = 0
        total_weight = 0
        
        for assessment_type, score in st.session_state.assessment_scores.items():
            if assessment_type in weights:
                total_score += score * weights[assessment_type]
                total_weight += weights[assessment_type]
        
        if total_weight == 0:
            return 0.0, "No valid assessments"
        
        overall_score = total_score / total_weight
        
        if overall_score >= 70:
            risk_level = "High Risk"
        elif overall_score >= 40:
            risk_level = "Moderate Risk"
        else:
            risk_level = "Low Risk"
        
        return overall_score, risk_level

    def generate_recommendations(self, risk_level: str) -> List[str]:
        """Generate recommendations based on risk level"""
        if risk_level == "High Risk":
            return [
                "Consult with a neurologist or geriatrician immediately",
                "Consider comprehensive neuropsychological testing",
                "Discuss memory concerns with family members",
                "Maintain a structured daily routine",
                "Consider joining a support group",
                "Review medications with healthcare provider"
            ]
        elif risk_level == "Moderate Risk":
            return [
                "Schedule a follow-up assessment in 6 months",
                "Engage in regular mental stimulation activities",
                "Maintain social connections and activities",
                "Follow a healthy diet (Mediterranean diet recommended)",
                "Engage in regular physical exercise",
                "Monitor symptoms and keep a journal"
            ]
        else:
            return [
                "Continue with regular health check-ups",
                "Maintain a healthy lifestyle",
                "Stay mentally and socially active",
                "Continue monitoring for any changes",
                "Practice stress management techniques"
            ]

class MemoryAssessment:
    def __init__(self):
        self.questions = [
            {
                'id': 'recent_events',
                'question': 'Can you tell me what you had for breakfast this morning?',
                'type': 'open',
                'scoring_criteria': ['specific_details', 'confidence', 'accuracy']
            },
            {
                'id': 'word_recall',
                'question': 'I\'m going to give you three words to remember: APPLE, PENNY, TABLE. Can you repeat them back to me?',
                'type': 'recall',
                'words': ['APPLE', 'PENNY', 'TABLE'],
                'max_score': 3
            },
            {
                'id': 'delayed_recall',
                'question': 'Can you remember the three words I asked you to remember earlier?',
                'type': 'delayed_recall',
                'words': ['APPLE', 'PENNY', 'TABLE'],
                'max_score': 3
            },
            {
                'id': 'personal_history',
                'question': 'Can you tell me your mother\'s maiden name or the name of your first pet?',
                'type': 'personal',
                'scoring_criteria': ['immediate_recall', 'confidence']
            }
        ]
        
    def score_response(self, question_id: str, response: str) -> int:
        """Score individual responses"""
        response_lower = response.lower().strip()
        
        if question_id == 'recent_events':
            if len(response_lower) < 10:
                return 70  # Very vague response
            elif 'don\'t remember' in response_lower or 'forgot' in response_lower:
                return 80
            elif len(response_lower) > 20 and any(word in response_lower for word in ['coffee', 'cereal', 'toast', 'eggs']):
                return 10
            else:
                return 30
                
        elif question_id in ['word_recall', 'delayed_recall']:
            target_words = ['apple', 'penny', 'table']
            recalled_words = sum(1 for word in target_words if word in response_lower)
            if recalled_words == 3:
                return 0
            elif recalled_words == 2:
                return 20
            elif recalled_words == 1:
                return 50
            else:
                return 90
                
        elif question_id == 'personal_history':
            if 'don\'t remember' in response_lower or len(response_lower) < 5:
                return 85
            else:
                return 15
                
        return 50

class LanguageAssessment:
    def __init__(self):
        self.questions = [
            {
                'id': 'naming',
                'question': 'Can you name as many animals as you can in one minute? Please list them.',
                'type': 'fluency',
                'category': 'animals',
                'time_limit': 60
            },
            {
                'id': 'sentence_completion',
                'question': 'Complete this sentence: "The early bird catches the..."',
                'type': 'completion',
                'expected': 'worm'
            },
            {
                'id': 'word_finding',
                'question': 'What do you call the thing you use to cut paper?',
                'type': 'naming',
                'expected': 'scissors'
            },
            {
                'id': 'repetition',
                'question': 'Please repeat this phrase: "No ifs, ands, or buts"',
                'type': 'repetition',
                'phrase': 'no ifs ands or buts'
            }
        ]
    
    def score_response(self, question_id: str, response: str) -> int:
        response_lower = response.lower().strip()
        
        if question_id == 'naming':
            animals = ['dog', 'cat', 'bird', 'fish', 'horse', 'cow', 'pig', 'sheep', 'goat', 'chicken', 
                      'duck', 'turkey', 'rabbit', 'mouse', 'rat', 'elephant', 'lion', 'tiger', 'bear', 'deer']
            count = sum(1 for animal in animals if animal in response_lower)
            if count >= 15:
                return 0
            elif count >= 10:
                return 20
            elif count >= 5:
                return 40
            else:
                return 70
                
        elif question_id == 'sentence_completion':
            if 'worm' in response_lower:
                return 0
            else:
                return 60
                
        elif question_id == 'word_finding':
            if 'scissors' in response_lower or 'scissor' in response_lower:
                return 0
            elif any(word in response_lower for word in ['cut', 'blade', 'sharp']):
                return 30
            else:
                return 70
                
        elif question_id == 'repetition':
            target_phrase = 'no ifs ands or buts'
            if target_phrase in response_lower:
                return 0
            else:
                return 50
                
        return 50

class OrientationAssessment:
    def __init__(self):
        current_date = datetime.now()
        self.questions = [
            {
                'id': 'date',
                'question': f'What is today\'s date? (Today is {current_date.strftime("%A, %B %d, %Y")})',
                'type': 'temporal',
                'answer': current_date
            },
            {
                'id': 'location',
                'question': 'Can you tell me what city and country you are currently in?',
                'type': 'spatial'
            },
            {
                'id': 'season',
                'question': 'What season is it currently?',
                'type': 'temporal',
                'answer': self.get_current_season()
            },
            {
                'id': 'day_of_week',
                'question': 'What day of the week is it today?',
                'type': 'temporal',
                'answer': current_date.strftime("%A").lower()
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
        response_lower = response.lower().strip()
        
        if question_id == 'date':
            current_date = datetime.now()
            if str(current_date.day) in response and str(current_date.month) in response:
                return 0
            elif str(current_date.day) in response or str(current_date.month) in response:
                return 30
            else:
                return 80
                
        elif question_id == 'location':
            if len(response_lower) < 5:
                return 70
            else:
                return 20
                
        elif question_id == 'season':
            current_season = self.get_current_season()
            if current_season in response_lower:
                return 0
            else:
                return 60
                
        elif question_id == 'day_of_week':
            current_day = datetime.now().strftime("%A").lower()
            if current_day in response_lower:
                return 0
            else:
                return 70
                
        return 50

class AttentionAssessment:
    def __init__(self):
        self.questions = [
            {
                'id': 'digit_span',
                'question': 'I will give you a sequence of numbers. Please repeat them back to me: 2, 7, 1, 8, 3',
                'type': 'digit_span',
                'sequence': [2, 7, 1, 8, 3]
            },
            {
                'id': 'serial_sevens',
                'question': 'Starting from 100, can you subtract 7 and keep subtracting 7? Give me the first 5 numbers.',
                'type': 'calculation',
                'expected': [93, 86, 79, 72, 65]
            },
            {
                'id': 'attention_sustained',
                'question': 'I will say a series of letters. Tap or say "yes" every time you hear the letter A: D-A-B-A-C-A-F-A-G',
                'type': 'sustained_attention',
                'target_count': 4
            }
        ]
    
    def score_response(self, question_id: str, response: str) -> int:
        response_lower = response.lower().strip()
        
        if question_id == 'digit_span':
            target_sequence = '27183'
            if target_sequence in response_lower.replace(' ', '').replace(',', ''):
                return 0
            else:
                correct_digits = sum(1 for digit in ['2', '7', '1', '8', '3'] if digit in response)
                if correct_digits >= 4:
                    return 20
                elif correct_digits >= 3:
                    return 40
                else:
                    return 70
                    
        elif question_id == 'serial_sevens':
            expected = [93, 86, 79, 72, 65]
            correct_count = sum(1 for num in expected if str(num) in response)
            if correct_count >= 4:
                return 0
            elif correct_count >= 3:
                return 30
            elif correct_count >= 2:
                return 50
            else:
                return 80
                
        elif question_id == 'attention_sustained':
            if '4' in response or 'four' in response_lower:
                return 0
            elif '3' in response or 'three' in response_lower:
                return 30
            else:
                return 70
                
        return 50

class ExecutiveFunctionAssessment:
    def __init__(self):
        self.questions = [
            {
                'id': 'planning',
                'question': 'If you needed to prepare for a dinner party for 8 people, what steps would you take? Please list at least 5 steps.',
                'type': 'planning',
                'min_steps': 5
            },
            {
                'id': 'problem_solving',
                'question': 'If you were locked out of your house, what would you do? Give me at least 3 different solutions.',
                'type': 'problem_solving',
                'min_solutions': 3
            },
            {
                'id': 'abstraction',
                'question': 'How are a banana and an orange similar?',
                'type': 'abstraction',
                'concept': 'fruit'
            },
            {
                'id': 'inhibition',
                'question': 'Name the color of these words, not the word itself: RED (written in blue), BLUE (written in green), GREEN (written in red)',
                'type': 'inhibition',
                'expected': ['blue', 'green', 'red']
            }
        ]
    
    def score_response(self, question_id: str, response: str) -> int:
        response_lower = response.lower().strip()
        
        if question_id == 'planning':
            planning_words = ['buy', 'shop', 'cook', 'clean', 'invite', 'prepare', 'menu', 'guest', 'table', 'food']
            count = sum(1 for word in planning_words if word in response_lower)
            if count >= 5:
                return 0
            elif count >= 3:
                return 30
            else:
                return 60
                
        elif question_id == 'problem_solving':
            solutions = ['call', 'window', 'key', 'locksmith', 'neighbor', 'friend', 'family', 'break', 'spare']
            count = sum(1 for solution in solutions if solution in response_lower)
            if count >= 3:
                return 0
            elif count >= 2:
                return 30
            else:
                return 70
                
        elif question_id == 'abstraction':
            if 'fruit' in response_lower:
                return 0
            elif any(word in response_lower for word in ['food', 'eat', 'sweet', 'grow', 'tree']):
                return 20
            else:
                return 60
                
        elif question_id == 'inhibition':
            correct_colors = ['blue', 'green', 'red']
            count = sum(1 for color in correct_colors if color in response_lower)
            if count == 3:
                return 0
            elif count == 2:
                return 30
            else:
                return 70
                
        return 50

def main():
    st.markdown("<h1 class='main-header'>🧠 Alzheimer's Detection Chatbot</h1>", unsafe_allow_html=True)
    
    # Initialize chatbot
    chatbot = AlzheimersChatbot()
    
    # Sidebar
    with st.sidebar:
        st.header("Assessment Progress")
        
        # Show progress
        completed_assessments = len(st.session_state.assessment_scores)
        total_assessments = len(chatbot.assessment_modules)
        progress = completed_assessments / total_assessments if total_assessments > 0 else 0
        
        st.progress(progress)
        st.write(f"Completed: {completed_assessments}/{total_assessments}")
        
        # Assessment modules
        st.subheader("Assessment Modules")
        for module_name, module in chatbot.assessment_modules.items():
            status = "✅" if module_name in st.session_state.assessment_scores else "⏳"
            st.write(f"{status} {module_name.title()} Assessment")
        
        # Disclaimer
        st.markdown("---")
        st.markdown("""
        <div class="warning-box">
        <strong>⚠️ Important Disclaimer:</strong><br>
        This tool is for educational purposes only and should not replace professional medical diagnosis. 
        Please consult a healthcare provider for proper evaluation.
        </div>
        """, unsafe_allow_html=True)

    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Chat Interface")
        
        # Chat history
        chat_container = st.container()
        with chat_container:
            chatbot.display_chat_history()
        
        # Start assessment button
        if not st.session_state.chat_history:
            if st.button("Start Alzheimer's Assessment", type="primary"):
                welcome_msg = """Hello! I'm here to help assess cognitive function through a series of questions. 
                
This assessment includes:
- Memory tests
- Language evaluation
- Orientation questions
- Attention tasks
- Executive function tests

The entire assessment takes about 15-20 minutes. Shall we begin with the memory assessment?"""
                
                chatbot.add_message(welcome_msg)
                st.session_state.current_assessment = 'memory'
                st.rerun()
        
        # User input
        if st.session_state.chat_history and not st.session_state.assessment_complete:
            user_input = st.text_input("Your response:", key="user_input")
            
            if st.button("Send", type="primary") and user_input:
                chatbot.add_message(user_input, is_user=True)
                
                # Process response and continue assessment
                if st.session_state.current_assessment:
                    process_assessment_response(chatbot, user_input)
                
                st.rerun()

    with col2:
        st.header("Assessment Results")
        
        if st.session_state.assessment_scores:
            # Display individual scores
         for assessment_type, score in st.session_state.assessment_scores.items():
               score_value = score[0]  # or however you intend to extract the correct value
               score_class = "score-high" if score_value >= 60 else "score-medium" if score_value >= 30 else "score-low"

               st.markdown(f"""
                <div class="assessment-card">
                    <h4>{assessment_type.title()} Assessment</h4>
                    <p class="{score_class}">Risk Score: {score}/100</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Overall assessment
        if len(st.session_state.assessment_scores) == len(chatbot.assessment_modules):
                overall_score, risk_level = chatbot.calculate_overall_risk()
                score_class = "score-high" if overall_score >= 60 else "score-medium" if overall_score >= 30 else "score-low"
                
                st.markdown(f"""
                <div class="assessment-card" style="border-left-color: #d32f2f;">
                    <h3>Overall Assessment</h3>
                    <p class="{score_class}">Risk Level: {risk_level}</p>
                    <p class="{score_class}">Overall Score: {overall_score:.1f}/100</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Recommendations
                st.subheader("Recommendations")
                recommendations = chatbot.generate_recommendations(risk_level)
                for i, rec in enumerate(recommendations, 1):
                    st.write(f"{i}. {rec}")
                
                # Visualization
                if st.button("Show Detailed Analysis"):
                    show_detailed_analysis()
        
        else:
            st.info("Complete assessments to see results")

def process_assessment_response(chatbot, user_input):
    """Process user response and continue with assessment"""
    current_assessment = st.session_state.current_assessment
    
    if current_assessment not in st.session_state.user_responses:
        st.session_state.user_responses[current_assessment] = []
    
    # Add response
    st.session_state.user_responses[current_assessment].append(user_input)
    
    # Get current module
    module = chatbot.assessment_modules[current_assessment]
    current_question_idx = len(st.session_state.user_responses[current_assessment]) - 1
    
    # Score the response
    if current_question_idx < len(module.questions):
        question = module.questions[current_question_idx]
        score = module.score_response(question['id'], user_input)
        
        # Store partial scores
        if f"{current_assessment}_partial" not in st.session_state.assessment_scores:
            st.session_state.assessment_scores[f"{current_assessment}_partial"] = []
        st.session_state.assessment_scores[f"{current_assessment}_partial"].append(score)
    
    # Check if current assessment is complete
    if len(st.session_state.user_responses[current_assessment]) >= len(module.questions):
        # Calculate final score for this assessment
        partial_scores = st.session_state.assessment_scores[f"{current_assessment}_partial"]
        final_score = np.mean(partial_scores)
        st.session_state.assessment_scores[current_assessment] = final_score
        
        # Move to next assessment
        assessment_order = ['memory', 'language', 'orientation', 'attention', 'executive']
        current_idx = assessment_order.index(current_assessment)
        
        if current_idx < len(assessment_order) - 1:
            next_assessment = assessment_order[current_idx + 1]
            st.session_state.current_assessment = next_assessment
            
            # Add transition message
            transition_messages = {
                'language': "Great! Now let's move on to language assessment.",
                'orientation': "Excellent! Next, I'll ask some orientation questions.",
                'attention': "Perfect! Now let's test attention and concentration.",
                'executive': "Almost done! Finally, let's assess executive function."
            }
            
            chatbot.add_message(transition_messages[next_assessment])
            
            # Ask first question of next assessment
            next_module = chatbot.assessment_modules[next_assessment]
            chatbot.add_message(next_module.questions[0]['question'])
        else:
            # All assessments complete
            st.session_state.assessment_complete = True
            chatbot.add_message("Assessment complete! Thank you for your participation. Please review your results in the sidebar.")
    else:
        # Continue with next question in current assessment
        next_question_idx = len(st.session_state.user_responses[current_assessment])
        if next_question_idx < len(module.questions):
            next_question = module.questions[next_question_idx]
            chatbot.add_message(next_question['question'])

def show_detailed_analysis():
    """Show detailed analysis with visualizations"""
    st.subheader("Detailed Cognitive Assessment Analysis")
    
    # Create radar chart
    categories = list(st.session_state.assessment_scores.keys())
    categories = [cat for cat in categories if not cat.endswith('_partial')]
    scores = [st.session_state.assessment_scores[cat] for cat in categories]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=scores,
        theta=[cat.title() for cat in categories],
        fill='toself',
        name='Risk Scores'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )),
        showlegend=True,
        title="Cognitive Assessment Profile"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Bar chart
    fig_bar = px.bar(
        x=[cat.title() for cat in categories],
        y=scores,
        title="Risk Scores by Assessment Category",
        labels={'x': 'Assessment Category', 'y': 'Risk Score'},
        color=scores,
        color_continuous_scale='RdYlGn_r'
    )
    
    st.plotly_chart(fig_bar, use_container_width=True)

if __name__ == "__main__":
    main()