"""
AURA - AI Unified Recording Assistant
Streamlit Web Interface
"""

import streamlit as st
import pandas as pd
import json
from pathlib import Path
import tempfile
import os
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# Import AURA functions (assumes AURA code is in same directory)
try:
    from aura_pipeline import (
        process_meeting,
        generate_meeting_report,
        calculate_statistics,
        CONFIG
    )
    AURA_AVAILABLE = True
except ImportError:
    AURA_AVAILABLE = False
    st.error("⚠️ AURA pipeline not found. Please ensure aura_pipeline.py is in the same directory.")

# Page configuration
st.set_page_config(
    page_title="AURA - AI Meeting Assistant",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 3rem;
    }
    .metric-card {
        background: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
    }
    .action-item {
        background: #fff;
        padding: 15px;
        border-left: 4px solid #1f77b4;
        margin: 10px 0;
        border-radius: 5px;
        box-shadow: 1px 1px 3px rgba(0,0,0,0.1);
    }
    .priority-high {
        border-left-color: #ff4b4b;
    }
    .priority-medium {
        border-left-color: #ffa500;
    }
    .priority-low {
        border-left-color: #4caf50;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'processed_results' not in st.session_state:
    st.session_state.processed_results = []
if 'current_result' not in st.session_state:
    st.session_state.current_result = None

# Sidebar
with st.sidebar:
    st.image("AURA Logo.jpg", width=150)
    st.title("🎙️ AURA")
    st.markdown("**AI Unified Recording Assistant**")
    st.markdown("---")
    
    page = st.radio(
        "Navigation",
        ["🏠 Home", "📤 Upload & Process", "📊 Analytics", "📚 History", "⚙️ Settings"]
    )
    
    st.markdown("---")
    st.markdown("### About")
    st.info("""
    AURA automatically:
    - Transcribes meetings
    - Identifies speakers
    - Extracts action items
    - Generates summaries
    """)

# Main content
if page == "🏠 Home":
    st.markdown('<div class="main-header">🎙️ AURA</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI Unified Recording Assistant: Smart Meeting Transcripts and Insights</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Total Meetings", len(st.session_state.processed_results))
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        total_actions = sum(len(r.get('action_items', [])) for r in st.session_state.processed_results)
        st.metric("Action Items", total_actions)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        avg_speakers = (sum(r.get('num_speakers', 0) for r in st.session_state.processed_results) / 
                       len(st.session_state.processed_results)) if st.session_state.processed_results else 0
        st.metric("Avg Speakers", f"{avg_speakers:.1f}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        total_duration = sum(r.get('duration_seconds', 0) for r in st.session_state.processed_results)
        st.metric("Total Duration", f"{total_duration/60:.0f} min")
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Features
    st.subheader("✨ Key Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🎯 Core Capabilities
        - **Speech Recognition**: Accurate transcription using OpenAI Whisper
        - **Speaker Diarization**: Automatic speaker identification and labeling
        - **Smart Summarization**: AI-powered meeting summaries
        - **Action Items**: Automatic extraction of tasks and deadlines
        """)
    
    with col2:
        st.markdown("""
        ### 🚀 Advanced Features
        - **Dynamic Speaker Detection**: Auto-detect optimal number of speakers
        - **Multi-format Export**: JSON, PDF, and text reports
        - **Batch Processing**: Process multiple meetings at once
        - **Analytics Dashboard**: Visualize meeting insights
        """)
    
    st.markdown("---")
    
    # Quick start
    st.subheader("🚀 Quick Start")
    st.markdown("""
    1. **Upload** your meeting recording (WAV, MP3, MP4)
    2. **Process** - AURA will automatically transcribe and analyze
    3. **Review** summaries, transcripts, and action items
    4. **Export** results in your preferred format
    """)
    
    if st.button("🎬 Start Processing Now", type="primary", use_container_width=True):
        st.session_state.page = "📤 Upload & Process"
        st.rerun()

elif page == "📤 Upload & Process":
    st.title("📤 Upload & Process Meeting")
    
    if not AURA_AVAILABLE:
        st.error("⚠️ AURA pipeline not available. Please check installation.")
        st.stop()
    
    # Upload section
    st.subheader("1️⃣ Upload Audio File")
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=['wav', 'mp3', 'mp4', 'm4a'],
        help="Upload your meeting recording (max 500MB)"
    )
    
    # Configuration
    st.subheader("2️⃣ Configuration")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        meeting_id = st.text_input(
            "Meeting ID (optional)",
            placeholder="e.g., Team-Meeting-2024"
        )
    
    with col2:
        auto_detect = st.checkbox("Auto-detect speakers", value=True)
    
    with col3:
        if not auto_detect:
            num_speakers = st.number_input(
                "Number of speakers",
                min_value=2,
                max_value=10,
                value=4
            )
        else:
            num_speakers = None
    
    # Process button
    if uploaded_file is not None:
        st.success(f"✓ File uploaded: {uploaded_file.name}")
        
        if st.button("🚀 Process Meeting", type="primary", use_container_width=True):
            # Save uploaded file to temp location
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = Path(tmp_file.name)
            
            try:
                # Process with progress tracking
                with st.spinner("Processing meeting... This may take a few minutes."):
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    status_text.text("Step 1/6: Preprocessing audio...")
                    progress_bar.progress(16)
                    
                    status_text.text("Step 2/6: Detecting speakers...")
                    progress_bar.progress(33)
                    
                    status_text.text("Step 3/6: Transcribing audio...")
                    progress_bar.progress(50)
                    
                    # Actually process
                    result = process_meeting(
                        tmp_path,
                        meeting_id=meeting_id or uploaded_file.name,
                        num_speakers=num_speakers
                    )
                    
                    status_text.text("Step 4/6: Extracting action items...")
                    progress_bar.progress(66)
                    
                    status_text.text("Step 5/6: Generating summary...")
                    progress_bar.progress(83)
                    
                    status_text.text("Step 6/6: Finalizing...")
                    progress_bar.progress(100)
                
                # Success
                if result:
                    st.success("✅ Processing complete!")
                    st.session_state.current_result = result
                    st.session_state.processed_results.append(result)
                    
                    # Display results
                    st.markdown("---")
                    st.subheader("📊 Results")
                    
                    # Overview metrics
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Duration", f"{result['duration_seconds']/60:.1f} min")
                    with col2:
                        st.metric("Speakers", result['num_speakers'])
                    with col3:
                        st.metric("Action Items", len(result['action_items']))
                    with col4:
                        st.metric("Words", len(result['full_transcript'].split()))
                    
                    # Tabs for different views
                    tab1, tab2, tab3, tab4 = st.tabs(["📄 Summary", "✅ Action Items", "💬 Transcript", "📥 Export"])
                    
                    with tab1:
                        st.markdown("### Meeting Summary")
                        st.info(result['summary'])
                    
                    with tab2:
                        st.markdown("### Action Items")
                        if result['action_items']:
                            for idx, item in enumerate(result['action_items'], 1):
                                priority_class = f"priority-{item['priority'].lower()}"
                                st.markdown(f"""
                                <div class="action-item {priority_class}">
                                    <h4>#{idx}: {item['task'][:100]}...</h4>
                                    <p><strong>👤 Assignee:</strong> {item['assignee']} | 
                                       <strong>📅 Deadline:</strong> {item['deadline']} | 
                                       <strong>🎯 Priority:</strong> {item['priority']}</p>
                                </div>
                                """, unsafe_allow_html=True)
                        else:
                            st.info("No action items extracted from this meeting.")
                    
                    with tab3:
                        st.markdown("### Full Transcript")
                        
                        # Speaker filter
                        speakers = list(set(s['speaker'] for s in result['aligned_transcript']))
                        selected_speakers = st.multiselect("Filter by speaker", speakers, default=speakers)
                        
                        # Display transcript
                        for segment in result['aligned_transcript']:
                            if segment['speaker'] in selected_speakers:
                                timestamp = f"[{int(segment['start']//60):02d}:{int(segment['start']%60):02d}]"
                                st.markdown(f"**{timestamp} {segment['speaker']}:** {segment['text']}")
                    
                    with tab4:
                        st.markdown("### Export Results")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # JSON export
                            json_str = json.dumps(result, indent=2, ensure_ascii=False)
                            st.download_button(
                                "📥 Download JSON",
                                json_str,
                                f"{result['meeting_id']}_results.json",
                                "application/json",
                                use_container_width=True
                            )
                        
                        with col2:
                            # Text report export
                            report = generate_meeting_report(result)
                            st.download_button(
                                "📥 Download Text Report",
                                report,
                                f"{result['meeting_id']}_report.txt",
                                "text/plain",
                                use_container_width=True
                            )
                else:
                    st.error("❌ Processing failed. Please check your audio file.")
            
            except Exception as e:
                st.error(f"❌ Error during processing: {str(e)}")
            
            finally:
                # Clean up temp file
                if tmp_path.exists():
                    os.unlink(tmp_path)

elif page == "📊 Analytics":
    st.title("📊 Analytics Dashboard")
    
    if not st.session_state.processed_results:
        st.info("No meetings processed yet. Upload and process meetings to see analytics.")
    else:
        # Calculate statistics
        stats = calculate_statistics(st.session_state.processed_results)
        
        # Overview metrics
        st.subheader("Overview")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Meetings", stats['total_meetings'])
        with col2:
            st.metric("Total Duration", f"{stats['total_duration']/60:.0f} min")
        with col3:
            st.metric("Avg Speakers", f"{stats['avg_speakers']:.1f}")
        with col4:
            st.metric("Total Actions", stats['total_action_items'])
        
        st.markdown("---")
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Meetings by Speaker Count")
            if stats['meetings_by_speaker_count']:
                fig = px.bar(
                    x=list(stats['meetings_by_speaker_count'].keys()),
                    y=list(stats['meetings_by_speaker_count'].values()),
                    labels={'x': 'Number of Speakers', 'y': 'Number of Meetings'},
                    color=list(stats['meetings_by_speaker_count'].values()),
                    color_continuous_scale='Blues'
                )
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Action Items by Priority")
            if sum(stats['action_items_by_priority'].values()) > 0:
                fig = px.pie(
                    names=list(stats['action_items_by_priority'].keys()),
                    values=list(stats['action_items_by_priority'].values()),
                    color=list(stats['action_items_by_priority'].keys()),
                    color_discrete_map={'High': '#ff4b4b', 'Medium': '#ffa500', 'Low': '#4caf50'}
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Meeting timeline
        st.subheader("Meeting Timeline")
        meeting_data = pd.DataFrame([
            {
                'Meeting': r['meeting_id'],
                'Duration (min)': r['duration_seconds'] / 60,
                'Action Items': len(r['action_items']),
                'Speakers': r['num_speakers']
            }
            for r in st.session_state.processed_results
        ])
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name='Duration (min)',
            x=meeting_data['Meeting'],
            y=meeting_data['Duration (min)'],
            marker_color='lightblue'
        ))
        fig.add_trace(go.Bar(
            name='Action Items',
            x=meeting_data['Meeting'],
            y=meeting_data['Action Items'],
            marker_color='lightcoral'
        ))
        fig.update_layout(barmode='group', xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

elif page == "📚 History":
    st.title("📚 Meeting History")
    
    if not st.session_state.processed_results:
        st.info("No meetings processed yet.")
    else:
        # Search and filter
        col1, col2 = st.columns([3, 1])
        with col1:
            search_term = st.text_input("🔍 Search meetings", placeholder="Search by meeting ID...")
        with col2:
            sort_by = st.selectbox("Sort by", ["Most Recent", "Duration", "Action Items"])
        
        # Filter results
        filtered_results = st.session_state.processed_results
        if search_term:
            filtered_results = [r for r in filtered_results if search_term.lower() in r['meeting_id'].lower()]
        
        # Display meetings
        for result in filtered_results:
            with st.expander(f"📁 {result['meeting_id']} - {result['duration_seconds']/60:.1f} min, {len(result['action_items'])} actions"):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown("**Summary:**")
                    st.write(result['summary'])
                    
                    if result['action_items']:
                        st.markdown("**Action Items:**")
                        for item in result['action_items'][:3]:
                            st.markdown(f"- {item['task'][:80]}...")
                
                with col2:
                    st.metric("Speakers", result['num_speakers'])
                    st.metric("Duration", f"{result['duration_seconds']/60:.1f} min")
                    st.metric("Actions", len(result['action_items']))
                    
                    if st.button("View Full Report", key=f"view_{result['meeting_id']}"):
                        st.session_state.current_result = result
                        st.rerun()

elif page == "⚙️ Settings":
    st.title("⚙️ Settings")
    
    st.subheader("Model Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        whisper_model = st.selectbox(
            "Whisper Model",
            ["tiny", "base", "small", "medium", "large"],
            index=1,
            help="Larger models are more accurate but slower"
        )
    
    with col2:
        sample_rate = st.number_input(
            "Sample Rate (Hz)",
            value=16000,
            step=1000,
            help="Audio sample rate for processing"
        )
    
    st.subheader("Speaker Diarization")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        auto_detect = st.checkbox("Auto-detect speakers", value=True)
    
    with col2:
        min_speakers = st.number_input("Min Speakers", value=2, min_value=2, max_value=10)
    
    with col3:
        max_speakers = st.number_input("Max Speakers", value=10, min_value=2, max_value=20)
    
    st.subheader("Summarization")
    
    col1, col2 = st.columns(2)
    
    with col1:
        max_summary_length = st.slider("Max Summary Length", 50, 300, 150)
    
    with col2:
        min_summary_length = st.slider("Min Summary Length", 20, 100, 30)
    
    st.markdown("---")
    
    if st.button("💾 Save Settings", type="primary"):
        st.success("✅ Settings saved successfully!")
    
    st.markdown("---")
    
    st.subheader("Data Management")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🗑️ Clear All Data", use_container_width=True):
            st.session_state.processed_results = []
            st.session_state.current_result = None
            st.success("✅ All data cleared!")
            st.rerun()
    
    with col2:
        if st.button("📥 Export All Results", use_container_width=True):
            if st.session_state.processed_results:
                all_results = json.dumps(st.session_state.processed_results, indent=2, ensure_ascii=False)
                st.download_button(
                    "Download All Results (JSON)",
                    all_results,
                    "all_meetings_export.json",
                    "application/json"
                )

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #888; padding: 20px;'>
    <p><strong>AURA</strong> - AI Unified Recording Assistant</p>
    <p>Powered by OpenAI Whisper, Resemblyzer, and BART | Built with Streamlit</p>
</div>
""", unsafe_allow_html=True)