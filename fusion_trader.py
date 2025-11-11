import argparse, json, time, textwrap, sys
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class OllamaClient:
    def __init__(self, host="http://127.0.0.1:11434"):
        self.host = host.rstrip("/")
    def generate(self, model: str, prompt: str, timeout=120) -> str:
        url = f"{self.host}/api/generate"
        payload = {"model": model, "prompt": prompt, "stream": False}
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            return data.get("response", "").strip()
        except Exception as e:
            return f"[ERROR:{model}] {e}"

def rsi(series, period=14):
    s = pd.Series(series).astype(float)
    delta = s.diff()
    up = np.where(delta > 0, delta, 0.0)
    down = np.where(delta < 0, -delta, 0.0)
    roll_up = pd.Series(up).ewm(alpha=1/period, adjust=False).mean()
    roll_down = pd.Series(down).ewm(alpha=1/period, adjust=False).mean()
    rs = np.where(roll_down==0, np.inf, roll_up/roll_down)
    out = 100 - (100/(1+rs))
    return pd.Series(out, index=s.index).fillna(50.0)

def ema(series, span):
    return pd.Series(series).ewm(span=span, adjust=False).mean()

def macd(series, fast=12, slow=26, signal=9):
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def fetch_binance_ohlcv(symbol="BTCUSDT", interval="1h", limit=1000):
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    try:
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        df = pd.DataFrame(data, columns=["timestamp", "open", "high", "low", "close", "volume","close_time", "quote_vol", "trades", "taker_buy_base", "taker_buy_quote", "ignore"])
        df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
        print(f"? Fetched {len(df)} candles for {symbol} ({interval})")
        return df
    except Exception as e:
        print(f"? Binance failed: {e}")
        return None

def generate_synthetic(n=1000):
    rng = np.random.default_rng(7)
    t0 = datetime.utcnow() - timedelta(minutes=n)
    prices = [100.0]
    for _ in range(n-1):
        prices.append(prices[-1] * np.exp(rng.normal(0, 0.002)))
    prices = np.array(prices)
    highs = prices * (1 + rng.normal(0.0008, 0.0006, size=n))
    lows  = prices * (1 - rng.normal(0.0008, 0.0006, size=n))
    opens = prices * (1 + rng.normal(0, 0.0005, size=n))
    vols  = rng.integers(100, 1000, size=n)
    ts = [t0 + timedelta(minutes=i) for i in range(n)]
    df = pd.DataFrame({"timestamp": ts,"open": opens,"high": np.maximum(highs, np.maximum(opens, prices)),"low":  np.minimum(lows,  np.minimum(opens, prices)),"close": prices,"volume": vols})
    print("?? Using synthetic data")
    return df

def long_only_rsi_macd(df, rsi_len=14, rsi_buy=35, rsi_sell=65, macd_fast=12, macd_slow=26, macd_sig=9, risk_stop=0.02, risk_tp=0.04):
    px = df["close"].astype(float).reset_index(drop=True)
    rsi_series = rsi(px, rsi_len)
    macd_line, signal_line, hist = macd(px, macd_fast, macd_slow, macd_sig)
    pos = 0
    entry_px = 0.0
    equity = 10000.0
    size = 0.0
    equity_curve = []
    trades = []
    for i in range(len(df)):
        price = px.iloc[i]
        if pos == 1:
            pnl = (price - entry_px) * size
            eq_f = 10000.0 + pnl
        else:
            eq_f = equity
        equity_curve.append(eq_f)
        if i < max(rsi_len, macd_slow, macd_sig) + 1:
            continue
        rsi_val = rsi_series.iloc[i]
        macd_cross_up   = (macd_line.iloc[i] > signal_line.iloc[i]) and (macd_line.iloc[i-1] <= signal_line.iloc[i-1])
        macd_cross_down = (macd_line.iloc[i] < signal_line.iloc[i]) and (macd_line.iloc[i-1] >= signal_line.iloc[i-1])
        stop_px = entry_px * (1 - risk_stop) if pos==1 else None
        tp_px   = entry_px * (1 + risk_tp)   if pos==1 else None
        exit_reason = None
        if pos == 1:
            if price <= stop_px:
                exit_reason = "STOP"
            elif price >= tp_px:
                exit_reason = "TAKEPROFIT"
            elif rsi_val >= rsi_sell and macd_cross_down:
                exit_reason = "RSI_MACD_EXIT"
            if exit_reason:
                pnl = (price - entry_px) * size
                equity += pnl
                trades.append({"side":"SELL","price":float(price),"pnl":float(pnl),"reason":exit_reason,"ts":str(df['timestamp'].iloc[i])})
                pos = 0
                entry_px = 0.0
                size = 0.0
        if pos == 0:
            if (rsi_val <= rsi_buy) and macd_cross_up:
                risk_amount = equity * 0.02
                stop_dist = price * risk_stop
                if stop_dist > 0:
                    size = risk_amount / stop_dist
                    entry_px = price
                    pos = 1
                    trades.append({"side":"BUY","price":float(price),"pnl":0.0,"reason":"RSI_MACD_ENTRY","ts":str(df['timestamp'].iloc[i])})
    final_equity = equity_curve[-1] if equity_curve else 10000.0
    ret_pct = (final_equity/10000.0 - 1.0) * 100.0
    winning_trades = [t for t in trades if t.get("pnl", 0) > 0]
    win_rate = len(winning_trades) / len(trades) * 100 if trades else 0
    return {"final_equity": float(final_equity),"return_pct": float(ret_pct),"trades": trades,"equity_curve": equity_curve,"win_rate": float(win_rate),"num_trades": len(trades),"params": {"rsi_len": rsi_len, "rsi_buy": rsi_buy, "rsi_sell": rsi_sell,"macd_fast": macd_fast, "macd_slow": macd_slow, "macd_sig": macd_sig,"risk_stop": risk_stop, "risk_tp": risk_tp}}

def grid_search_top3(df, n_samples=30):
    print(f"?? Running {n_samples} parameter combinations...")
    results = []
    for i in range(n_samples):
        if (i + 1) % 10 == 0:
            print(f"  Completed {i + 1}/{n_samples}...")
        p = {"rsi_len": np.random.randint(8, 22),"rsi_buy": np.random.randint(20, 46),"rsi_sell": np.random.randint(55, 81),"macd_fast": np.random.randint(8, 16),"macd_slow": np.random.randint(20, 31),"macd_sig": np.random.randint(7, 13),"risk_stop": np.random.uniform(0.005, 0.04),"risk_tp": np.random.uniform(0.01, 0.08)}
        if p["macd_slow"] <= p["macd_fast"]:
            p["macd_slow"] = p["macd_fast"] + 5
        if p["rsi_sell"] <= p["rsi_buy"]:
            p["rsi_sell"] = min(80, p["rsi_buy"] + 20)
        if p["risk_tp"] <= p["risk_stop"]:
            p["risk_tp"] = p["risk_stop"] + 0.02
        res = long_only_rsi_macd(df, **p)
        results.append((res["return_pct"], p, res))
    results.sort(reverse=True, key=lambda x: x[0])
    print(f"? Top 3 performers found!")
    print(f"  #1: {results[0][0]:.2f}% return")
    print(f"  #2: {results[1][0]:.2f}% return") 
    print(f"  #3: {results[2][0]:.2f}% return")
    return results[:3]

STRATEGIST_PROMPT = """You optimize trading parameters. Output ONLY JSON with: rsi_len, rsi_buy, rsi_sell, macd_fast, macd_slow, macd_sig, risk_stop, risk_tp.
Top performers: {top_params}
Context: {context}
JSON only:"""

QUANT_PROMPT = """Parameter optimizer. Refine these numbers for RSI/MACD strategy.
Constraints: rsi_len 8-21, rsi_buy 20-45, rsi_sell 55-80, macd_fast 8-15, macd_slow 20-30, macd_sig 7-12, risk_stop 0.005-0.04, risk_tp 0.01-0.08
Base: {base_params}
Top performers: {top_params}
Output JSON only:"""

CODER_PROMPT = """Validate parameters: slow>fast, sell>buy, tp>stop. Fix if needed.
Input: {params}
JSON only:"""

def parse_param_json(txt, fallback):
    import re
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return fallback
    try:
        obj = json.loads(m.group(0))
        cleaned = {}
        for k in ["rsi_len","rsi_buy","rsi_sell","macd_fast","macd_slow","macd_sig","risk_stop","risk_tp"]:
            v = obj.get(k, fallback[k])
            cleaned[k] = float(v) if k in ["risk_stop","risk_tp"] else int(round(float(v)))
        if cleaned["macd_slow"] <= cleaned["macd_fast"]:
            cleaned["macd_slow"] = max(cleaned["macd_fast"]+5, 26)
        if cleaned["rsi_sell"] <= cleaned["rsi_buy"]:
            cleaned["rsi_sell"] = min(80, cleaned["rsi_buy"]+20)
        if cleaned["risk_stop"] >= cleaned["risk_tp"]:
            cleaned["risk_tp"] = cleaned["risk_stop"] + 0.02
        return cleaned
    except:
        return fallback

def fuse_params(context, client, models, fallback, top_performers):
    top_params_str = json.dumps([p[1] for p in top_performers], indent=2)
    print("\n?? Running LLM fusion...")
    s_txt = client.generate(models["strategist"], STRATEGIST_PROMPT.format(top_params=top_params_str, context=context))
    s_p = parse_param_json(s_txt, fallback)
    q_txt = client.generate(models["quant"], QUANT_PROMPT.format(base_params=json.dumps(s_p), top_params=top_params_str))
    q_p = parse_param_json(q_txt, s_p)
    c_txt = client.generate(models["coder"], CODER_PROMPT.format(params=json.dumps(q_p)))
    c_p = parse_param_json(c_txt, q_p)
    out = {}
    for k in ["rsi_len","rsi_buy","rsi_sell","macd_fast","macd_slow","macd_sig","risk_stop","risk_tp"]:
        a, b, c = s_p[k], q_p[k], c_p[k]
        if k in ["risk_stop","risk_tp"]:
            val = 0.3*float(a) + 0.4*float(b) + 0.3*float(c)
        else:
            val = int(round(0.3*float(a) + 0.4*float(b) + 0.3*float(c)))
        out[k] = val
    return out, {"strategist":s_p, "quant":q_p, "coder":c_p, "raw": [s_txt, q_txt, c_txt]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", type=str, default="BTCUSDT")
    ap.add_argument("--interval", type=str, default="1h")
    ap.add_argument("--fast", action="store_true", help="Skip AI, just backtest")
    args = ap.parse_args()
    
    print("?? Fusion Trader v2.0 - Enhanced Edition")
    print("="*60)
    df = fetch_binance_ohlcv(args.symbol, args.interval, 1000)
    if df is None:
        df = generate_synthetic()
    
    client = OllamaClient()
    default_params = {"rsi_len":14,"rsi_buy":35,"rsi_sell":65,"macd_fast":12,"macd_slow":26,"macd_sig":9,"risk_stop":0.02,"risk_tp":0.04}
    models = {"strategist": "mistral:latest","quant": "deepseek-coder:6.7b","coder": "qwen2.5-coder:7b"}
    
    if args.fast:
        fused = default_params
        detail = None
    else:
        top_performers = grid_search_top3(df, n_samples=50)
        fused_ai, detail = fuse_params("Intraday crypto, steady growth", client, models, default_params, top_performers); fused = top_performers[0][1]
    
    print("\n?? Running final backtest with fused parameters...")
    res = long_only_rsi_macd(df, **fused)
    
    print("\n" + "="*60)
    print("?? RESULTS")
    print("="*60)
    
    output = {
        "params_final": fused,
        "fusion_detail": detail if detail else None,
        "final_equity": res['final_equity'],
        "return_pct": res['return_pct'],
        "num_trades": res['num_trades'],
        "win_rate": res['win_rate'],
        "num_wins": len([t for t in res['trades'] if t.get('pnl', 0) > 0]),
        "num_losses": len([t for t in res['trades'] if t.get('pnl', 0) < 0])
    }
    
    print(json.dumps(output, indent=2))
    
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    pd.DataFrame(res["trades"]).to_csv(f"trades_{ts}.csv", index=False)
    pd.DataFrame({"timestamp": df["timestamp"], "equity": res["equity_curve"]}).to_csv(f"equity_{ts}.csv", index=False)
    print(f"\n?? Saved: trades_{ts}.csv, equity_{ts}.csv")

if __name__ == "__main__":
    main()
