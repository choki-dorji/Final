from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any, Callable
import requests
import xml.etree.ElementTree as ET
import ollama
import os
import logging
import asyncio
from datetime import datetime
import json
import uuid
from enum import Enum
from functools import wraps

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="arXiv Research Summarizer", version="3.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Create directories
os.makedirs("summaries", exist_ok=True)
os.makedirs("comparisons", exist_ok=True)
os.makedirs("workflows", exist_ok=True)

# Models
class SearchRequest(BaseModel):
    query: str
    max_results: int = 5
    model: str = "llama3.2:3b"

class UnifiedRequest(BaseModel):
    query: str
    max_results: int = 5
    model: str = "llama3.2:3b"
    force_action: Optional[str] = None

class UnifiedResponse(BaseModel):
    success: bool
    action: str
    content: str
    data: Optional[Dict[str, Any]] = None
    papers_used: int = 0
    model: str
    query: str
    reasoning: str
    confidence: float
    error: Optional[str] = None

class Paper(BaseModel):
    title: str
    authors: List[str]
    summary: str
    link: str

class SearchResponse(BaseModel):
    success: bool
    papers: List[Paper]
    total_results: int
    query: str
    error: Optional[str] = None

class SummaryResponse(BaseModel):
    success: bool
    summary: str
    papers_used: int
    model: str
    query: str
    error: Optional[str] = None
    saved_path: Optional[str] = None

class ComparisonItem(BaseModel):
    paper_title: str
    research_focus: str
    methodology: str
    tools_techniques: str
    advantages: str
    limitations: str

class ComparisonResponse(BaseModel):
    success: bool
    comparison_table: List[ComparisonItem]
    comparison_text: str
    papers_compared: int
    model: str
    query: str
    error: Optional[str] = None
    saved_path: Optional[str] = None

class ModelInfo(BaseModel):
    name: str
    size: str
    description: str

class ModelsResponse(BaseModel):
    available_models: List[ModelInfo]
    current_model: str

# Automation Models
class AutomationType(str, Enum):
    LITERATURE_REVIEW = "literature_review"
    RESEARCH_GAP_ANALYSIS = "research_gap_analysis"
    METHODOLOGY_COMPARISON = "methodology_comparison"
    TREND_ANALYSIS = "trend_analysis"
    CUSTOM_WORKFLOW = "custom_workflow"

class AutomationRequest(BaseModel):
    query: str
    automation_type: AutomationType
    max_results: int = 10
    model: str = "llama3.2:3b"
    custom_instructions: Optional[str] = None
    include_summary: bool = True
    include_comparison: bool = True
    include_trends: bool = False

class AutomationResponse(BaseModel):
    success: bool
    workflow_id: str
    status: str
    results: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    progress: Optional[Dict[str, Any]] = None

class WorkflowStatus(BaseModel):
    workflow_id: str
    status: str
    progress: Dict[str, Any]
    results: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: str
    updated_at: str

class ToolResponse(BaseModel):
    success: bool
    data: Optional[Any] = None
    message: str
    tool_name: str
    execution_time: Optional[float] = None

# Tool Decorator
def tool(name: str = None, description: str = None, category: str = "general"):
    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            start_time = datetime.now()
            try:
                result = await func(*args, **kwargs)
                execution_time = (datetime.now() - start_time).total_seconds()
                
                if isinstance(result, dict) and 'success' in result:
                    return result
                
                return ToolResponse(
                    success=True,
                    data=result,
                    message=f"Tool {name or func.__name__} executed successfully",
                    tool_name=name or func.__name__,
                    execution_time=execution_time
                )
                
            except Exception as e:
                execution_time = (datetime.now() - start_time).total_seconds()
                logger.error(f"Tool {name or func.__name__} failed: {e}")
                return ToolResponse(
                    success=False,
                    data=None,
                    message=f"Tool {name or func.__name__} failed: {str(e)}",
                    tool_name=name or func.__name__,
                    execution_time=execution_time
                )
        
        wrapper._is_tool = True
        wrapper._tool_name = name or func.__name__
        wrapper._tool_description = description or func.__doc__
        wrapper._tool_category = category
        
        return wrapper
    return decorator

# Tool Registry
class ToolRegistry:
    def __init__(self):
        self.tools = {}
    
    def register(self, func):
        self.tools[func._tool_name] = {
            'function': func,
            'name': func._tool_name,
            'description': func._tool_description,
            'category': func._tool_category
        }
        return func
    
    def get_tool(self, name):
        return self.tools.get(name)
    
    def list_tools(self):
        return list(self.tools.values())

# Create tool registry
tool_registry = ToolRegistry()

# Configuration
CUSTOM_HOST = "http://10.9.0.5:11434"
client = ollama.Client(host=CUSTOM_HOST)

# Available models configuration
AVAILABLE_MODELS = {
    "llama3.2:3b": {
        "size": "3B",
        "description": "Small text model - Fast and efficient"
    },
    "deepseek-r1:1.5b": {
        "size": "1.5B", 
        "description": "Thinking model - Good for reasoning"
    },
    "gemma3:4b": {
        "size": "4B",
        "description": "Small text and image model - Balanced"
    },
    "gemma3:270m": {
        "size": "270M",
        "description": "Very small text model - Ultra fast"
    }
}

# Automation workflows configuration
AUTOMATION_WORKFLOWS = {
    AutomationType.LITERATURE_REVIEW: {
        "name": "Literature Review",
        "description": "Comprehensive analysis of research papers including summary, comparison, and key findings",
        "steps": ["search", "summarize", "compare", "synthesize"],
        "category": "analysis"
    },
    AutomationType.RESEARCH_GAP_ANALYSIS: {
        "name": "Research Gap Analysis",
        "description": "Identify gaps and opportunities in current research",
        "steps": ["search", "compare", "gap_analysis"],
        "category": "analysis"
    },
    AutomationType.METHODOLOGY_COMPARISON: {
        "name": "Methodology Comparison", 
        "description": "Detailed comparison of research methods and approaches",
        "steps": ["search", "methodology_analysis", "compare"],
        "category": "comparison"
    },
    AutomationType.TREND_ANALYSIS: {
        "name": "Trend Analysis",
        "description": "Analyze research trends and emerging topics",
        "steps": ["search", "trend_analysis", "future_directions"],
        "category": "analysis"
    },
    AutomationType.CUSTOM_WORKFLOW: {
        "name": "Custom Workflow",
        "description": "Custom analysis based on user instructions",
        "steps": ["search", "custom_analysis"],
        "category": "custom"
    }
}

class ArxivSummarizer:
    def __init__(self, client):
        self.client = client
        self.current_model = "llama3.2:3b"
        self.active_workflows = {}
    
    def check_ollama_available(self) -> bool:
        """Check if Ollama is running and available"""
        try:
            self.client.list()
            return True
        except Exception as e:
            logger.error(f"Ollama connection error: {e}")
            return False
    
    def get_available_models(self) -> List[str]:
        """Get list of available Ollama models"""
        try:
            models = self.client.list()
            return [model['name'] for model in models.get('models', [])]
        except Exception as e:
            logger.error(f"Error getting models: {e}")
            return list(AVAILABLE_MODELS.keys())
    
    async def analyze_user_intent(self, user_query: str, model: str = None) -> Dict[str, Any]:
        """
        Analyze user query to determine the appropriate action using AI.
        Returns the action type and processed query.
        """
        if model is None:
            model = self.current_model

        system_prompt = """You are a research assistant that analyzes user queries to determine the best action.
        
Available actions:
- search: Simple paper search and listing
- summarize: Generate comprehensive summary of papers
- compare: Detailed comparison of methodologies and findings  
- gap_analysis: Identify research gaps and opportunities
- trend_analysis: Analyze research trends and future directions

Analyze the user's query and return JSON with:
- action: one of the above actions
- processed_query: the cleaned research topic
- confidence: confidence score 0-1
- reasoning: brief explanation of your choice

Examples:
User: "find papers about machine learning" -> {"action": "search", "processed_query": "machine learning", "confidence": 0.9, "reasoning": "User wants to find papers"}
User: "summarize research on transformers" -> {"action": "summarize", "processed_query": "transformers", "confidence": 0.95, "reasoning": "User explicitly asked for summary"}
User: "compare deep learning approaches" -> {"action": "compare", "processed_query": "deep learning approaches", "confidence": 0.9, "reasoning": "User wants comparison"}
User: "what are the research gaps in AI?" -> {"action": "gap_analysis", "processed_query": "AI", "confidence": 0.85, "reasoning": "User is asking about research gaps"}
User: "analyze trends in quantum computing" -> {"action": "trend_analysis", "processed_query": "quantum computing", "confidence": 0.88, "reasoning": "User wants trend analysis"}
"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Analyze this query: {user_query}"}
        ]

        try:
            response = ollama.chat(
                model=model, 
                messages=messages,
                options={'temperature': 0.1, 'num_predict': 1000}
            )
            
            response_text = response['message']['content'].strip()
            
            # Extract JSON from response
            try:
                start_idx = response_text.find('{')
                end_idx = response_text.rfind('}') + 1
                if start_idx != -1 and end_idx != -1:
                    json_str = response_text[start_idx:end_idx]
                    intent_data = json.loads(json_str)
                    
                    # Validate required fields
                    if all(k in intent_data for k in ['action', 'processed_query', 'confidence', 'reasoning']):
                        return intent_data
            except json.JSONDecodeError:
                pass
                
            # Fallback: simple keyword matching if AI parsing fails
            return self._fallback_intent_analysis(user_query)
            
        except Exception as e:
            logger.error(f"Intent analysis error: {e}")
            return self._fallback_intent_analysis(user_query)

    def _fallback_intent_analysis(self, user_query: str) -> Dict[str, Any]:
        """Fallback intent analysis using keyword matching"""
        query_lower = user_query.lower()
        
        if any(word in query_lower for word in ['compare', 'comparison', 'vs', 'versus', 'difference']):
            return {
                "action": "compare",
                "processed_query": user_query,
                "confidence": 0.8,
                "reasoning": "Keyword detection: comparison terms found"
            }
        elif any(word in query_lower for word in ['gap', 'missing', 'opportunity', 'future work', 'limitation']):
            return {
                "action": "gap_analysis", 
                "processed_query": user_query,
                "confidence": 0.8,
                "reasoning": "Keyword detection: gap analysis terms found"
            }
        elif any(word in query_lower for word in ['trend', 'future', 'emerging', 'direction', 'evolution']):
            return {
                "action": "trend_analysis",
                "processed_query": user_query,
                "confidence": 0.8,
                "reasoning": "Keyword detection: trend analysis terms found"
            }
        elif any(word in query_lower for word in ['summarize', 'summary', 'overview', 'synthesize']):
            return {
                "action": "summarize",
                "processed_query": user_query,
                "confidence": 0.9,
                "reasoning": "Keyword detection: summarization terms found"
            }
        else:
            # Default to summary for general research queries
            return {
                "action": "summarize",
                "processed_query": user_query,
                "confidence": 0.7,
                "reasoning": "Default action: general research query"
            }
    
    def search_arxiv(self, query: str, max_results: int = 5) -> List[Paper]:
        """
        Search papers on arXiv by topic keyword.
        """
        base_url = "http://export.arxiv.org/api/query?"
        params = {
            "search_query": query,
            "start": 0,
            "max_results": max_results
        }
        
        try:
            response = requests.get(base_url, params=params, timeout=30)
            if response.status_code != 200:
                raise HTTPException(status_code=500, detail=f"arXiv API error: {response.status_code}")

            root = ET.fromstring(response.content)
            ns = {'arxiv': 'http://www.w3.org/2005/Atom'}

            papers = []
            for entry in root.findall('arxiv:entry', ns):
                title = entry.find('arxiv:title', ns)
                summary = entry.find('arxiv:summary', ns)
                link = entry.find('arxiv:id', ns)
                
                if title is not None and summary is not None and link is not None:
                    authors = []
                    for author in entry.findall('arxiv:author', ns):
                        name = author.find('arxiv:name', ns)
                        if name is not None:
                            authors.append(name.text)
                    
                    papers.append(Paper(
                        title=title.text.strip(),
                        authors=authors,
                        summary=summary.text.strip(),
                        link=link.text
                    ))

            return papers
            
        except requests.exceptions.Timeout:
            raise HTTPException(status_code=408, detail="arXiv API request timed out")
        except Exception as e:
            logger.error(f"arXiv search error: {e}")
            raise HTTPException(status_code=500, detail=f"arXiv search failed: {str(e)}")
    
    async def summarize_with_ollama(self, papers: List[Paper], model: str = None) -> str:
        """
        Summarize retrieved arXiv papers using a local Ollama model.
        """
        if not papers:
            return "No papers found for summarization."

        if model is None:
            model = self.current_model

        # Combine paper information
        combined_text = ""
        for i, paper in enumerate(papers, 1):
            combined_text += f"=== Paper {i} ===\n"
            combined_text += f"Title: {paper.title}\n"
            combined_text += f"Authors: {', '.join(paper.authors)}\n"
            combined_text += f"Abstract: {paper.summary}\n\n"

        system_prompt = (
            "You are a research assistant specializing in summarizing academic papers. "
            "Analyze the following research paper abstracts from arXiv and provide a comprehensive summary. "
            "Focus on:\n"
            "1. Common themes and findings across the papers\n"
            "2. Key innovations and methodologies\n"
            "3. Overall implications and future directions\n"
            "4. Relationships between different papers\n\n"
            "Provide a clear, well-structured synthesis that helps researchers understand the current state of this field."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Please summarize these research papers:\n\n{combined_text}"}
        ]

        try:
            response = ollama.chat(
                model=model, 
                messages=messages,
                options={'temperature': 0.2, 'num_predict': 4000}
            )
            
            return response['message']['content'].strip()
            
        except Exception as e:
            logger.error(f"Ollama summarization error: {e}")
            raise HTTPException(status_code=500, detail=f"Summarization failed: {str(e)}")
    
    async def compare_papers_with_ollama(self, papers: List[Paper], model: str = None) -> Dict[str, Any]:
        """
        Compare retrieved arXiv papers and generate structured JSON comparison.
        """
        if not papers:
            return {"comparison_table": [], "comparison_text": "No papers found for comparison."}

        if model is None:
            model = self.current_model

        # Combine paper information
        combined_text = ""
        for i, paper in enumerate(papers, 1):
            combined_text += f"=== Paper {i} ===\n"
            combined_text += f"Title: {paper.title}\n"
            combined_text += f"Authors: {', '.join(paper.authors)}\n"
            combined_text += f"Abstract: {paper.summary}\n\n"

        system_prompt = (
            "You are a scientific analyst. Compare the research papers and return a JSON array where each object has:\n"
            "- paper_title: The title of the paper\n"
            "- research_focus: Main research focus/objective\n" 
            "- methodology: Research methods and approaches used\n"
            "- tools_techniques: Specific tools, algorithms, or techniques\n"
            "- advantages: Key advantages and strengths\n"
            "- limitations: Limitations and weaknesses\n\n"
            "Return ONLY valid JSON, no other text. Make the comparison concise but informative."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Compare these papers and return JSON:\n\n{combined_text}"}
        ]

        try:
            response = ollama.chat(
                model=model, 
                messages=messages,
                options={'temperature': 0.1, 'num_predict': 4000}
            )
            
            response_text = response['message']['content'].strip()
            
            # Try to extract JSON from the response
            try:
                # Look for JSON array in the response
                start_idx = response_text.find('[')
                end_idx = response_text.rfind(']') + 1
                
                if start_idx != -1 and end_idx != -1:
                    json_str = response_text[start_idx:end_idx]
                    comparison_data = json.loads(json_str)
                    
                    # Validate the structure
                    if isinstance(comparison_data, list):
                        validated_data = []
                        for item in comparison_data:
                            if isinstance(item, dict):
                                validated_item = {
                                    "paper_title": item.get("paper_title", "N/A"),
                                    "research_focus": item.get("research_focus", "N/A"),
                                    "methodology": item.get("methodology", "N/A"),
                                    "tools_techniques": item.get("tools_techniques", "N/A"),
                                    "advantages": item.get("advantages", "N/A"),
                                    "limitations": item.get("limitations", "N/A")
                                }
                                validated_data.append(validated_item)
                        
                        return {
                            "comparison_table": validated_data,
                            "comparison_text": "Comparison generated successfully."
                        }
                
                # If JSON parsing fails, return structured data manually
                return self._create_manual_comparison(papers, response_text)
                
            except json.JSONDecodeError as e:
                logger.warning(f"JSON parsing failed, creating manual comparison: {e}")
                return self._create_manual_comparison(papers, response_text)
            
        except Exception as e:
            logger.error(f"Ollama comparison error: {e}")
            raise HTTPException(status_code=500, detail=f"Comparison failed: {str(e)}")
    
    def _create_manual_comparison(self, papers: List[Paper], response_text: str) -> Dict[str, Any]:
        """Create a structured comparison when JSON parsing fails"""
        comparison_table = []
        
        for paper in papers:
            comparison_table.append({
                "paper_title": paper.title,
                "research_focus": "Extracted from analysis",
                "methodology": "Based on paper content", 
                "tools_techniques": "Detailed in research",
                "advantages": "Key strengths identified",
                "limitations": "Areas for improvement"
            })
        
        return {
            "comparison_table": comparison_table,
            "comparison_text": response_text
        }

    async def analyze_research_gaps(self, papers: List[Paper], model: str = None) -> str:
        """Analyze research gaps in the papers"""
        if not papers:
            return "No papers found for gap analysis."

        if model is None:
            model = self.current_model

        combined_text = ""
        for i, paper in enumerate(papers, 1):
            combined_text += f"=== Paper {i} ===\n"
            combined_text += f"Title: {paper.title}\n"
            combined_text += f"Abstract: {paper.summary}\n\n"

        system_prompt = (
            "You are a research analyst specializing in identifying research gaps. "
            "Analyze the following papers and identify:\n"
            "1. Unexplored research questions\n"
            "2. Methodological limitations\n"
            "3. Contradictory findings\n"
            "4. Emerging opportunities\n"
            "5. Future research directions\n\n"
            "Provide a structured analysis of research gaps and opportunities."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Identify research gaps in these papers:\n\n{combined_text}"}
        ]

        try:
            response = ollama.chat(
                model=model, 
                messages=messages,
                options={'temperature': 0.3, 'num_predict': 3000}
            )
            return response['message']['content'].strip()
        except Exception as e:
            logger.error(f"Gap analysis error: {e}")
            return f"Gap analysis failed: {str(e)}"

    async def analyze_trends(self, papers: List[Paper], model: str = None) -> str:
        """Analyze research trends in the papers"""
        if not papers:
            return "No papers found for trend analysis."

        if model is None:
            model = self.current_model

        combined_text = ""
        for i, paper in enumerate(papers, 1):
            combined_text += f"=== Paper {i} ===\n"
            combined_text += f"Title: {paper.title}\n"
            combined_text += f"Abstract: {paper.summary}\n\n"

        system_prompt = (
            "You are a research trend analyst. Analyze the following papers and identify:\n"
            "1. Emerging research themes\n"
            "2. Evolution of methodologies\n"
            "3. Collaborative patterns\n"
            "4. Impactful contributions\n"
            "5. Future trajectory predictions\n\n"
            "Provide insights about research trends and their implications."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Analyze research trends in these papers:\n\n{combined_text}"}
        ]

        try:
            response = ollama.chat(
                model=model, 
                messages=messages,
                options={'temperature': 0.3, 'num_predict': 3000}
            )
            return response['message']['content'].strip()
        except Exception as e:
            logger.error(f"Trend analysis error: {e}")
            return f"Trend analysis failed: {str(e)}"

    def save_summary(self, topic: str, summary_text: str) -> str:
        """Save the generated summary to a file for later use."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"summaries/{topic.replace(' ', '_')}_{timestamp}_summary.txt"
        
        try:
            with open(filename, "w", encoding="utf-8") as f:
                f.write(summary_text)
            return filename
        except Exception as e:
            logger.error(f"Error saving summary: {e}")
            return None

    def save_comparison(self, topic: str, comparison_data: Dict[str, Any]) -> str:
        """Save the generated comparison to a file for later use."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"comparisons/{topic.replace(' ', '_')}_{timestamp}_comparison.json"
        
        try:
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(comparison_data, f, indent=2)
            return filename
        except Exception as e:
            logger.error(f"Error saving comparison: {e}")
            return None

# Initialize the summarizer
summarizer = ArxivSummarizer(client)

# Tool Definitions with @tool decorator
@tool(name="search_papers", description="Search arXiv for research papers on a given topic", category="search")
async def search_papers_tool(query: str, max_results: int = 5):
    """Search arXiv for papers on a given topic"""
    papers = summarizer.search_arxiv(query, max_results)
    return {
        "papers": [paper.dict() for paper in papers],
        "total_results": len(papers),
        "query": query
    }

@tool(name="summarize_papers", description="Search and summarize arXiv papers using AI", category="analysis")
async def summarize_papers_tool(query: str, max_results: int = 5, model: str = None):
    """Search and summarize arXiv papers"""
    if model is None:
        model = summarizer.current_model
    
    papers = summarizer.search_arxiv(query, max_results)
    if not papers:
        return {"error": "No papers found for the given query"}
    
    summary = await summarizer.summarize_with_ollama(papers, model)
    saved_path = summarizer.save_summary(query, summary)
    
    return {
        "summary": summary,
        "papers_used": len(papers),
        "model": model,
        "query": query,
        "saved_path": saved_path
    }

@tool(name="compare_papers", description="Compare research papers and generate structured analysis", category="comparison")
async def compare_papers_tool(query: str, max_results: int = 5, model: str = None):
    """Compare research papers and generate structured analysis"""
    if model is None:
        model = summarizer.current_model
    
    papers = summarizer.search_arxiv(query, max_results)
    if not papers:
        return {"error": "No papers found for the given query"}
    
    comparison = await summarizer.compare_papers_with_ollama(papers, model)
    saved_path = summarizer.save_comparison(query, comparison)
    
    return {
        "comparison": comparison,
        "papers_compared": len(papers),
        "model": model,
        "query": query,
        "saved_path": saved_path
    }

@tool(name="analyze_research_gaps", description="Identify research gaps and opportunities in papers", category="analysis")
async def analyze_gaps_tool(query: str, max_results: int = 5, model: str = None):
    """Analyze research gaps in papers"""
    if model is None:
        model = summarizer.current_model
    
    papers = summarizer.search_arxiv(query, max_results)
    if not papers:
        return {"error": "No papers found for the given query"}
    
    gap_analysis = await summarizer.analyze_research_gaps(papers, model)
    
    return {
        "gap_analysis": gap_analysis,
        "papers_analyzed": len(papers),
        "model": model,
        "query": query
    }

@tool(name="analyze_trends", description="Analyze research trends and future directions", category="analysis")
async def analyze_trends_tool(query: str, max_results: int = 5, model: str = None):
    """Analyze research trends in papers"""
    if model is None:
        model = summarizer.current_model
    
    papers = summarizer.search_arxiv(query, max_results)
    if not papers:
        return {"error": "No papers found for the given query"}
    
    trend_analysis = await summarizer.analyze_trends(papers, model)
    
    return {
        "trend_analysis": trend_analysis,
        "papers_analyzed": len(papers),
        "model": model,
        "query": query
    }

# Register all tools
tools = [
    search_papers_tool,
    summarize_papers_tool,
    compare_papers_tool,
    analyze_gaps_tool,
    analyze_trends_tool
]

for tool_func in tools:
    tool_registry.register(tool_func)

# API Endpoints
@app.get("/")
async def read_index():
    return FileResponse('static/index.html')

@app.get("/api/health")
async def health_check():
    """Check if Ollama and arXiv are available"""
    ollama_available = summarizer.check_ollama_available()
    available_models = summarizer.get_available_models()
    
    return {
        "status": "healthy",
        "ollama_available": ollama_available,
        "available_models": available_models,
        "current_model": summarizer.current_model,
        "host": CUSTOM_HOST
    }

@app.get("/api/models")
async def get_models():
    """Get available models with descriptions"""
    available_models = summarizer.get_available_models()
    
    models_info = []
    for model_name in available_models:
        if model_name in AVAILABLE_MODELS:
            info = AVAILABLE_MODELS[model_name]
            models_info.append(ModelInfo(
                name=model_name,
                size=info["size"],
                description=info["description"]
            ))
        else:
            models_info.append(ModelInfo(
                name=model_name,
                size="Unknown",
                description="Custom model"
            ))
    
    return ModelsResponse(
        available_models=models_info,
        current_model=summarizer.current_model
    )

@app.post("/api/process", response_model=UnifiedResponse)
async def process_research_query(request: UnifiedRequest):
    """
    Unified endpoint that intelligently processes research queries.
    The AI determines whether to search, summarize, compare, etc.
    """
    try:
        logger.info(f"Processing research query: {request.query}")
        
        # Determine action (use forced action if provided, otherwise analyze intent)
        if request.force_action:
            intent = {
                "action": request.force_action,
                "processed_query": request.query,
                "confidence": 1.0,
                "reasoning": "Action forced by user"
            }
        else:
            intent = await summarizer.analyze_user_intent(request.query, request.model)
        
        action = intent["action"]
        processed_query = intent["processed_query"]
        
        logger.info(f"Determined action: {action} (confidence: {intent['confidence']})")
        
        # Search for papers (common first step for all actions except simple search)
        papers = summarizer.search_arxiv(processed_query, request.max_results)
        
        if not papers:
            return UnifiedResponse(
                success=False,
                action=action,
                content="",
                papers_used=0,
                model=request.model,
                query=request.query,
                reasoning=intent["reasoning"],
                confidence=intent["confidence"],
                error="No papers found for the given query"
            )
        
        # Execute the determined action
        result_content = ""
        result_data = {"papers": [paper.dict() for paper in papers]}
        
        if action == "search":
            # For simple search, just return the papers
            result_content = f"Found {len(papers)} papers on '{processed_query}':\n\n"
            for i, paper in enumerate(papers, 1):
                result_content += f"{i}. **{paper.title}**\n"
                result_content += f"   Authors: {', '.join(paper.authors)}\n"
                result_content += f"   [View Paper]({paper.link})\n\n"
            
        elif action == "summarize":
            summary = await summarizer.summarize_with_ollama(papers, request.model)
            result_content = summary
            saved_path = summarizer.save_summary(processed_query, summary)
            result_data["saved_path"] = saved_path
            
        elif action == "compare":
            comparison = await summarizer.compare_papers_with_ollama(papers, request.model)
            result_content = comparison["comparison_text"]
            result_data["comparison_table"] = comparison["comparison_table"]
            result_data["saved_path"] = summarizer.save_comparison(processed_query, comparison)
            
        elif action == "gap_analysis":
            gap_analysis = await summarizer.analyze_research_gaps(papers, request.model)
            result_content = gap_analysis
            result_data["analysis_type"] = "gap_analysis"
            
        elif action == "trend_analysis":
            trend_analysis = await summarizer.analyze_trends(papers, request.model)
            result_content = trend_analysis
            result_data["analysis_type"] = "trend_analysis"
        
        return UnifiedResponse(
            success=True,
            action=action,
            content=result_content,
            data=result_data,
            papers_used=len(papers),
            model=request.model,
            query=request.query,
            reasoning=intent["reasoning"],
            confidence=intent["confidence"]
        )
        
    except HTTPException as e:
        print(e)
        return UnifiedResponse(
            success=False,
            action="error",
            content="",
            papers_used=0,
            model=request.model,
            query=request.query,
            reasoning="Error during processing",
            confidence=0.0,
            error=e.detail
        )
    except Exception as e:
        logger.error(f"Unified processing error: {e}")
        return UnifiedResponse(
            success=False,
            action="error",
            content="",
            papers_used=0,
            model=request.model,
            query=request.query,
            reasoning="Unexpected error during processing",
            confidence=0.0,
            error=str(e)
        )

# Keep existing endpoints for backward compatibility
@app.post("/api/search", response_model=SearchResponse)
async def search_papers(request: SearchRequest):
    """Search arXiv for papers on a given topic"""
    try:
        logger.info(f"Searching arXiv for: {request.query}")
        
        papers = summarizer.search_arxiv(request.query, request.max_results)
        
        return SearchResponse(
            success=True,
            papers=papers,
            total_results=len(papers),
            query=request.query
        )
        
    except HTTPException as e:
        return SearchResponse(
            success=False,
            papers=[],
            total_results=0,
            query=request.query,
            error=e.detail
        )
    except Exception as e:
        logger.error(f"Search error: {e}")
        return SearchResponse(
            success=False,
            papers=[],
            total_results=0,
            query=request.query,
            error=str(e)
        )

@app.post("/api/summarize", response_model=SummaryResponse)
async def summarize_papers(request: SearchRequest):
    """Search and summarize arXiv papers"""
    try:
        logger.info(f"Summarizing papers for: {request.query} using model: {request.model}")
        
        # Search for papers
        papers = summarizer.search_arxiv(request.query, request.max_results)
        
        if not papers:
            return SummaryResponse(
                success=False,
                summary="",
                papers_used=0,
                model=request.model,
                query=request.query,
                error="No papers found for the given query"
            )
        
        # Summarize papers
        summary = await summarizer.summarize_with_ollama(papers, request.model)
        
        # Save summary
        saved_path = summarizer.save_summary(request.query, summary)
        
        return SummaryResponse(
            success=True,
            summary=summary,
            papers_used=len(papers),
            model=request.model,
            query=request.query,
            saved_path=saved_path
        )
        
    except HTTPException as e:
        return SummaryResponse(
            success=False,
            summary="",
            papers_used=0,
            model=request.model,
            query=request.query,
            error=e.detail
        )
    except Exception as e:
        logger.error(f"Summarization error: {e}")
        return SummaryResponse(
            success=False,
            summary="",
            papers_used=0,
            model=request.model,
            query=request.query,
            error=str(e)
        )

@app.post("/api/compare", response_model=ComparisonResponse)
async def compare_papers(request: SearchRequest):
    """Search and compare arXiv papers - returns structured JSON for table display"""
    try:
        logger.info(f"Comparing papers for: {request.query} using model: {request.model}")
        
        # Search for papers
        papers = summarizer.search_arxiv(request.query, request.max_results)
        
        if not papers:
            return ComparisonResponse(
                success=False,
                comparison_table=[],
                comparison_text="",
                papers_compared=0,
                model=request.model,
                query=request.query,
                error="No papers found for the given query"
            )
        
        # Compare papers and get structured data
        comparison_result = await summarizer.compare_papers_with_ollama(papers, request.model)
        
        # Save comparison
        saved_path = summarizer.save_comparison(request.query, comparison_result)
        
        return ComparisonResponse(
            success=True,
            comparison_table=comparison_result["comparison_table"],
            comparison_text=comparison_result["comparison_text"],
            papers_compared=len(papers),
            model=request.model,
            query=request.query,
            saved_path=saved_path
        )
        
    except HTTPException as e:
        return ComparisonResponse(
            success=False,
            comparison_table=[],
            comparison_text="",
            papers_compared=0,
            model=request.model,
            query=request.query,
            error=e.detail
        )
    except Exception as e:
        logger.error(f"Comparison error: {e}")
        return ComparisonResponse(
            success=False,
            comparison_table=[],
            comparison_text="",
            papers_compared=0,
            model=request.model,
            query=request.query,
            error=str(e)
        )

@app.post("/api/set-model")
async def set_model(model: str):
    """Change the current model"""
    try:
        available_models = summarizer.get_available_models()
        if model not in available_models:
            return {"success": False, "error": f"Model {model} not available"}
        
        summarizer.current_model = model
        return {"success": True, "message": f"Model changed to {model}"}
    except Exception as e:
        return {"success": False, "error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)