"""Fusion Trader - Web Interface"""
from flask import Flask, render_template, request, jsonify
import json
import os
from datetime import datetime
import subprocess
import threading

app = Flask(__name__)
running_backtests = {}

@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/api/backtest/start', methods=['POST'])
def start_backtest():
    try:
        data = request.json
        symbol = data.get('symbol', 'BTCUSDT')
        interval = data.get('interval', '1h')
        fast_mode = data.get('fast_mode', False)
        
        backtest_id = f"bt_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        cmd = ['python', 'fusion_trader.py', '--symbol', symbol, '--interval', interval]
        if fast_mode:
            cmd.append('--fast')
        
        def run_backtest():
            result = subprocess.run(cmd, capture_output=True, text=True)
            running_backtests[backtest_id] = {
                'status': 'completed' if result.returncode == 0 else 'failed',
                'output': result.stdout,
                'error': result.stderr
            }
        
        thread = threading.Thread(target=run_backtest)
        thread.start()
        
        running_backtests[backtest_id] = {
            'status': 'running',
            'symbol': symbol,
            'interval': interval,
            'started': datetime.now().isoformat()
        }
        
        return jsonify({'backtest_id': backtest_id, 'status': 'started'})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/backtest/<backtest_id>', methods=['GET'])
def get_backtest_status(backtest_id):
    if backtest_id not in running_backtests:
        return jsonify({'error': 'Backtest not found'}), 404
    return jsonify(running_backtests[backtest_id])

@app.route('/api/results', methods=['GET'])
def list_results():
    results_dir = './results'
    if not os.path.exists(results_dir):
        return jsonify({'results': []})
    
    files = []
    for f in os.listdir(results_dir):
        if f.startswith('trades_') and f.endswith('.csv'):
            files.append({
                'filename': f,
                'timestamp': f.replace('trades_', '').replace('.csv', ''),
            })
    
    return jsonify({'results': sorted(files, key=lambda x: x['timestamp'], reverse=True)})

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Fusion Trader - Web Interface")
    print("="*60)
    print("📡 Server: http://localhost:8080")
    print("🌐 Open your browser: http://localhost:8080")
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=8080, debug=True)
