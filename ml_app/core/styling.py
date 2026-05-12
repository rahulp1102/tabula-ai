import streamlit as st

def apply_theme():
    """
    Injects custom CSS to modernize the Streamlit application aesthetics.
    Features: Inter font, sleek SaaS styling, beautiful metric cards, tabs, and buttons.
    """
    custom_css = """
    <style>
        /* 1. Global Typography & Hide Sidebar Nav */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        * {
            font-family: 'Inter', sans-serif;
        }

        /* 2. Primary Button Styling */
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #3B82F6 0%, #2563EB 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 6px !important;
            padding: 0.5rem 1.25rem !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
            box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.2), 0 2px 4px -1px rgba(37, 99, 235, 0.1) !important;
            transition: all 0.2s ease-in-out !important;
        }
        
        .stButton > button[kind="primary"]:hover {
            transform: translateY(-1px) !important;
            box-shadow: 0 6px 8px -1px rgba(37, 99, 235, 0.3), 0 4px 6px -1px rgba(37, 99, 235, 0.2) !important;
        }

        /* 3. Secondary Buttons */
        .stButton > button[kind="secondary"] {
            background-color: transparent !important;
            border: 1px solid var(--primary-color) !important;
            border-radius: 6px !important;
            color: var(--text-color) !important;
            font-weight: 500 !important;
            transition: all 0.2s ease !important;
        }

        .stButton > button[kind="secondary"]:hover {
            border-color: var(--text-color) !important;
            background-color: var(--secondary-background-color) !important;
        }

        /* 4. Input Elements */
        div[data-baseweb="input"] > div, 
        div[data-baseweb="select"] > div {
            border-radius: 6px !important;
            transition: all 0.2s ease !important;
        }
        
        div[data-baseweb="input"] > div:hover,
        div[data-baseweb="select"] > div:hover {
            border-color: var(--primary-color) !important;
        }
        
        div[data-baseweb="input"] > div:focus-within,
        div[data-baseweb="select"] > div:focus-within {
            border-color: #3B82F6 !important;
            box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.15) !important;
        }

        /* 5. Metrics styling for high visibility */
        [data-testid="stMetricValue"] {
            font-weight: 700 !important;
            font-size: 2rem !important;
            line-height: 1.2 !important;
        }
        
        [data-testid="stMetricLabel"] {
            font-weight: 500 !important;
            font-size: 0.9rem !important;
            text-transform: uppercase !important;
            letter-spacing: 0.025em !important;
        }

        [data-testid="stMetricDelta"] {
            font-weight: 600 !important;
            font-size: 0.9rem !important;
        }

        /* 6. Expanders */
        .streamlit-expanderHeader {
            font-weight: 500 !important;
            border-radius: 6px !important;
            transition: all 0.2s ease !important;
            background-color: transparent !important;
        }

        /* 7. Containers / Cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 10px !important;
            border: 1px solid var(--secondary-background-color) !important;
            padding: 1.25rem !important;
            margin-bottom: 1rem !important;
            transition: box-shadow 0.2s ease, transform 0.2s ease !important;
        }
        
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -2px rgba(0, 0, 0, 0.05) !important;
        }

        /* 8. Tabs Styling */
        button[data-baseweb="tab"] {
            font-weight: 500 !important;
            padding: 0.75rem 1.5rem !important;
            border-radius: 6px 6px 0 0 !important;
            transition: all 0.2s ease !important;
        }

        button[data-baseweb="tab"]:hover {
            background-color: var(--secondary-background-color) !important;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            color: var(--primary-color) !important;
            background-color: transparent !important;
        }
        
        div[data-baseweb="tab-highlight"] {
            background-color: var(--primary-color) !important;
            height: 3px !important;
            border-radius: 3px 3px 0 0 !important;
        }

        /* 9. Sidebar styling */
        section[data-testid="stSidebar"] {
            border-right: 1px solid var(--secondary-background-color) !important;
        }

        /* 10. SaaS Utility Classes */
        .page-header {
            font-size: 2.5rem !important;
            font-weight: 800 !important;
            margin-bottom: 0.5rem !important;
            background: linear-gradient(135deg, #2563EB, #4F46E5);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        
        .page-subtitle {
            font-size: 1.1rem !important;
            color: #64748B !important;
            margin-bottom: 2rem !important;
            font-weight: 400 !important;
        }
        
        .badge {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.85rem;
            font-weight: 600;
            margin-right: 0.5rem;
        }
        
        .badge-success {
            background-color: rgba(16, 185, 129, 0.1);
            color: #10B981;
            border: 1px solid rgba(16, 185, 129, 0.2);
        }
        
        .badge-warning {
            background-color: rgba(245, 158, 11, 0.1);
            color: #F59E0B;
            border: 1px solid rgba(245, 158, 11, 0.2);
        }

        .badge-error {
            background-color: rgba(239, 68, 68, 0.1);
            color: #EF4444;
            border: 1px solid rgba(239, 68, 68, 0.2);
        }
        
        /* 11. Clean Tables */
        [data-testid="stDataFrame"] {
            border-radius: 8px !important;
            overflow: hidden !important;
            border: 1px solid var(--secondary-background-color) !important;
        }

    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)


