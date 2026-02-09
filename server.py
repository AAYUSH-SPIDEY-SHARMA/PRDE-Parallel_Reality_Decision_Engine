"""
PRDE Web Server — Real API Integration
Connects the frontend UI to the actual PRDE decision engine.
"""

from flask import Flask, render_template, jsonify, request, send_from_directory
from flask_cors import CORS
import os
import sys
import uuid
import traceback

# Add prde to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prde.orchestrator import run_prde
from prde.llm.constants import LLM_MODE_ENV_VAR, MODE_GEMINI, MODE_MOCK, get_llm_mode
from prde.llm.mock_client import MockGeminiClient

app = Flask(__name__, 
            template_folder='.',  # Serve from root directory
            static_folder='static')
CORS(app)

# Store active runs
active_runs = {}


@app.route('/')
def index():
    """Serve the main PRDE frontend."""
    return send_from_directory('.', 'frontend.html')


@app.route('/api/query', methods=['POST'])
def run_query():
    """
    Execute a PRDE query and return results.
    
    Request body:
        {"query": "Your decision query here", "mode": "mock" or "live"}
    
    Returns:
        Full PRDE result with worlds, debate, verdict
    """
    try:
        data = request.get_json()
        query = data.get('query', '').strip()
        mode = data.get('mode', 'mock')  # Default to mock for safety
        
        if not query:
            return jsonify({"error": "Query is required"}), 400
        
        # Set LLM mode
        if mode == 'live':
            os.environ[LLM_MODE_ENV_VAR] = MODE_GEMINI
            from prde.llm.gemini_live import GeminiLiveClient
            client = GeminiLiveClient(call_delay=2)  # 2 second delay for safety
        else:
            os.environ[LLM_MODE_ENV_VAR] = MODE_MOCK
            client = MockGeminiClient()
        
        # Run PRDE pipeline
        result = run_prde(query, gemini_client=client)
        
        # Generate run ID
        run_id = str(uuid.uuid4())[:8]
        
        # Format response for frontend
        response = format_response(result, query, run_id, mode)
        
        # Store for later retrieval
        active_runs[run_id] = response
        
        return jsonify(response)
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({
            "error": str(e),
            "status": "ERROR",
            "message": "PRDE execution failed. Check server logs for details."
        }), 500


def format_response(result: dict, query: str, run_id: str, mode: str) -> dict:
    """
    Format PRDE result for frontend consumption.
    Matches the structure expected by frontend.html
    """
    # Extract data from PRDE result
    worlds = result.get('worlds', [])
    debate_history = result.get('debate_history', [])
    final_snapshot = result.get('final_snapshot', {})
    
    # Build worlds data for frontend
    worlds_data = []
    world_archetypes = [
        {'id': 'optimist', 'name': 'OPTIMIST', 'avatar': '🌟', 'role': 'Best-Case Scenario'},
        {'id': 'realist', 'name': 'PRAGMATIST', 'avatar': '⚖️', 'role': 'Expected-Case Scenario'},
        {'id': 'economist', 'name': 'ANALYST', 'avatar': '📊', 'role': 'Quantitative Scenario'},
        {'id': 'geopolitical', 'name': 'STRATEGIST', 'avatar': '🎯', 'role': 'Long-Term Scenario'},
        {'id': 'pessimist', 'name': 'SKEPTIC', 'avatar': '🔍', 'role': 'Stress-Test Scenario'},
    ]
    
    for i, world in enumerate(worlds):
        archetype = world_archetypes[i % len(world_archetypes)]
        worlds_data.append({
            'id': archetype['id'],
            'name': archetype['name'],
            'avatar': archetype['avatar'],
            'role': archetype['role'],
            'stance': world.get('stance', 'ANALYZING'),
            'scenario': world.get('scenario', world.get('description', '')),
            'axioms': world.get('axioms', []),
            'outcome': world.get('outcome', world.get('prediction', ''))
        })
    
    # Build debate data for frontend
    debate_data = []
    agent_map = {
        'optimistic': 'optimist',
        'baseline': 'realist', 
        'pessimistic': 'pessimist',
        'optimist': 'optimist',
        'realist': 'realist',
        'economist': 'economist',
        'strategist': 'geopolitical',
        'skeptic': 'pessimist'
    }
    
    for i, entry in enumerate(debate_history):
        agent_name = entry.get('agent', 'unknown').lower().replace('agent-', '').replace('agent_', '')
        agent_id = agent_map.get(agent_name, 'realist')
        
        debate_data.append({
            'agent': agent_id,
            'type': 'support' if entry.get('type', '').lower() == 'support' else 'attack',
            'round': entry.get('round', i + 1),
            'claim': entry.get('claim', entry.get('content', '')),
            'evidence': entry.get('evidence', entry.get('citations', '')),
            'weight': entry.get('weight', 0.75),
            'qbafDelta': entry.get('qbaf_delta', '+0.000'),
            'qbafNew': entry.get('qbaf_new', 0.5)
        })
    
    # Extract verdict information
    final_status = final_snapshot.get('final_status', result.get('status', 'PENDING'))
    final_utility = final_snapshot.get('final_utility', result.get('utility', 0.5))
    sprt_state = final_snapshot.get('sprt_state', result.get('sprt', {}))
    
    # Determine verdict
    is_robust = 'ROBUST' in str(final_status).upper()
    verdict = {
        'status': final_status,
        'is_robust': is_robust,
        'final_strength': final_utility,
        'rounds': len(debate_data),
        'worlds': len(worlds_data),
        'citations': sum(1 for d in debate_data if d.get('evidence')),
        'evidence_level': min(0.95, final_utility + 0.1) if is_robust else max(0.3, final_utility - 0.1),
        'sprt': {
            'llr': sprt_state.get('log_likelihood_ratio', sprt_state.get('llr', 0)),
            'upper_threshold': sprt_state.get('upper_threshold', 4.595),
            'lower_threshold': sprt_state.get('lower_threshold', -4.595),
            'converged': 'CONVERGED' in str(final_status).upper()
        }
    }
    
    return {
        'run_id': run_id,
        'query': query,
        'mode': mode,
        'status': 'SUCCESS',
        'worlds': worlds_data,
        'debate': debate_data,
        'verdict': verdict,
        'raw_result': result  # Include raw for debugging
    }


@app.route('/api/runs/<run_id>')
def get_run(run_id):
    """Retrieve a previously executed run."""
    if run_id not in active_runs:
        return jsonify({"error": "Run not found"}), 404
    return jsonify(active_runs[run_id])


@app.route('/api/health')
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "mode": get_llm_mode(),
        "version": "1.0.0"
    })


if __name__ == '__main__':
    print("\n" + "="*60)
    print("PRDE Web Server")
    print("="*60)
    print("\n🌐 Open http://localhost:5000 in your browser")
    print("\n📋 API Endpoints:")
    print("   POST /api/query   - Run PRDE analysis")
    print("   GET  /api/health  - Health check")
    print("   GET  /api/runs/<id> - Get previous run")
    print("\n" + "="*60 + "\n")
    
    app.run(debug=True, port=5000, host='0.0.0.0')
