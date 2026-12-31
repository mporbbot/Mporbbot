"""MP Trendline V15 — unchanged V9 entries, strict parent-contact and acceleration exits; post-exit review; backtest only."""
import csv, json, math, sys, time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
FEE=.001
SLIP=.0002
HALF_SPREAD=.0002
COST=SLIP+HALF_SPREAD
WARMUP=6*86400
STEP=1800
RESULT=Path("momentum_backtest_results_v15.json")
TRADES=Path("momentum_backtest_trades_v15.csv")
SUMMARY=Path("momentum_backtest_comparison_v15.csv")
SIGNAL_CSV=Path("momentum_backtest_signals_v15.csv")
VARIANTS=[("v8_breakout",81,"struct2"),
          ("v9_break_direct",91,"v9_direct"),
          ("v9_retest_flag5",92,"v9_flag5"),
          ("v10_A_1h_break",101,"v9_flag5"),
          ("v10_A_1h_retest",102,"v9_flag5"),
          ("v10_B_30m_break",103,"v9_flag5"),
          ("v10_B_30m_retest",104,"v9_flag5"),
          ("v10_C_4h_30m_break",105,"v9_flag5"),
          ("v10_C_4h_30m_retest",106,"v9_flag5")]
REJECTIONS=Path("momentum_backtest_rejections_v15.csv")
CHART_DIR=Path("trendline_v15_charts")
CHART_ZIP=Path("trendline_v15_charts.zip")
CHART_INDEX=Path("trendline_v15_chart_index.json")
FIELDS="time symbol setup entry_time exit_time entry exit stake initial_stop final_stop highest lowest mfe_pct mae_pct duration_min gross_pnl fees net_pnl reason trail_active variant period entry_kind risk_usdt net_r redraws flag_holds profit_locked net_mfe_pct profit_lock_time profit_lock_stop".split()

def stamp(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat()

def atomic_csv(path,rows,fields):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

# V11 infrastructure: fixed-window jobs, atomic page/model checkpoints
# and compact disk-backed candles. Entry rules are unchanged.
import os, gzip, mmap, struct, uuid, fcntl
from contextlib import contextmanager

JOB_FILE=Path("momentum_backtest_job_v15.json")
JOB_LOCK=Path("momentum_backtest_worker.lock")
JOB_ROOT=Path("momentum_backtest_cache_v15")
OWNER_FILE=Path("momentum_telegram_owner.json")
CACHE_DIR=None
RECORD=struct.Struct("<5d")
EMPTY=RECORD.pack(float("nan"),0,0,0,0)

def private_dir(path):
    path.mkdir(parents=True,exist_ok=True,mode=0o700)
    return path

def durable_json(path,obj):
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        os.chmod(tmp,0o600)
        json.dump(obj,f,allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    tmp.replace(path)

def checkpoint(path,obj):
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("wb") as raw:
        os.chmod(tmp,0o600)
        with gzip.GzipFile(fileobj=raw,mode="wb",mtime=0) as f:
            f.write(json.dumps(obj,allow_nan=False,separators=(",",":")).encode())
        raw.flush(); os.fsync(raw.fileno())
    tmp.replace(path)

def read_checkpoint(path):
    with gzip.open(path,"rt",encoding="utf-8") as f: return json.load(f)

def cached_page(symbol,kind,a,b,url,timeout):
    path=None
    if CACHE_DIR is not None:
        # exchange pages are immutable for this fixed historical interval.
        folder=private_dir(CACHE_DIR/"pages"/symbol/kind)
        path=folder/f"{a}_{b}.json.gz"
        if path.exists():
            try: return read_checkpoint(path)
            except (OSError,ValueError,EOFError):
                print("CACHE_PAGE_RETRY",symbol,kind,a,flush=True)
    for attempt in range(5):
        try:
            with urlopen(url,timeout=timeout) as r: payload=json.load(r)
            if payload.get("code")!="200000": raise RuntimeError(str(payload)[:200])
            if not isinstance(payload.get("data"),list): raise RuntimeError("Invalid candle response")
            if path is not None:
                # Missing/empty intervals can be transient; don't cache empty pages.
                if payload["data"]: checkpoint(path,payload)
            time.sleep(.15)
            return payload
        except Exception:
            if attempt==4: raise
            time.sleep(2**attempt)

class DiskCandles:
    """Mapping compatible with the original minute-candle dict.
    Missing candles stay missing; binary floats round-trip exactly."""
    def __init__(self,path,start,end,first,last,count):
        self.start,self.end,self.first,self.last,self.count=start,end,first,last,count
        if path.stat().st_size != ((end-start)//60)*RECORD.size:
            raise RuntimeError("Invalid minute cache size")
        self.file=path.open("rb")
        self.mm=mmap.mmap(self.file.fileno(),0,access=mmap.ACCESS_READ)
        self.bars30=None
    def __len__(self): return self.count
    def get(self,t,default=None):
        if t<self.start or t>=self.end or (t-self.start)%60: return default
        vals=RECORD.unpack_from(self.mm,((t-self.start)//60)*RECORD.size)
        return (t,*vals) if not math.isnan(vals[0]) else default
    def __getitem__(self,t):
        row=self.get(t)
        if row is None: raise KeyError(t)
        return row
    def __contains__(self,t): return self.get(t) is not None
    def __iter__(self):
        for t in range(self.first,self.last+60,60):
            if t in self: yield t
    def items(self):
        for t in range(self.first,self.last+60,60):
            row=self.get(t)
            if row is not None: yield t,row
    def values(self):
        for _,row in self.items(): yield row
    def close(self):
        self.mm.close(); self.file.close()

def disk_minutes(symbol,start,end):
    folder=private_dir(CACHE_DIR/"minutes")
    path=folder/(symbol+".bin"); info=folder/(symbol+".json")
    if info.exists() and path.exists():
        try:
            d=json.loads(info.read_text())
            if d["start"]==start and d["end"]==end:
                result=DiskCandles(path,**d)
                print("MINUTES_REUSED",symbol,len(result),flush=True)
                return result
        except (OSError,ValueError,KeyError,TypeError,RuntimeError): pass
    rows=download(symbol,start,end)
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        os.chmod(tmp,0o600)
        for t in range(start,end,60):
            row=rows.get(t)
            f.write(RECORD.pack(*row[1:]) if row is not None else EMPTY)
        f.flush(); os.fsync(f.fileno())
    d=dict(start=start,end=end,first=min(rows),last=max(rows),count=len(rows))
    tmp.replace(path); durable_json(info,d)
    del rows
    return DiskCandles(path,**d)

def load_job():
    if not JOB_FILE.exists(): return None
    return json.loads(JOB_FILE.read_text(encoding="utf-8"))

def new_job(days,stake,symbols,maxpos,charts,end=None):
    return dict(job_id=uuid.uuid4().hex,days=days,stake=stake,symbols=list(symbols),
                maxpos=maxpos,charts=charts,end=end if end is not None else int(time.time())//STEP*STEP,
                status="queued",phase="start",completed_coins=0,completed_models=0)

@contextmanager
def worker_lock():
    with JOB_LOCK.open("a+b") as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError("Backtest worker already running")
        try: yield
        finally: fcntl.flock(f,fcntl.LOCK_UN)

def worker_running():
    with JOB_LOCK.open("a+b") as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return True
        fcntl.flock(f,fcntl.LOCK_UN)
        return False

def job_progress(job,**fields):
    job.update(fields)
    job["updated"]=stamp()
    durable_json(JOB_FILE,job)

def run_saved_job(job_id):
    global CACHE_DIR
    with worker_lock():
        job=load_job()
        if not job or job["job_id"]!=job_id: raise RuntimeError("Job ID mismatch")
        if job["status"]=="done": return
        CACHE_DIR=private_dir(private_dir(JOB_ROOT)/job_id)
        try:
            try: os.nice(10)
            except OSError: pass
            job_progress(job,status="running",error=None)
            run_backtest(job["days"],job["stake"],job["symbols"],job["maxpos"],job["charts"],job=job)
            job_progress(job,status="done",phase="done")
        except Exception as exc:
            job_progress(job,status="failed",error=str(exc)[:500])
            raise
        finally: CACHE_DIR=None

def tail_log(path,length=3300):
    if not path.exists(): return "Ingen logg."
    with path.open("rb") as f:
        f.seek(max(0,path.stat().st_size-length*4))
        return f.read().decode("utf-8",errors="replace")[-length:]


def download(symbol, start, end):
    rows = {}
    for page,a in enumerate(range(start, end, 1400 * 60),1):
        b = min(end, a + 1400 * 60)
        if page==1 or page%20==0: print(f"{symbol} 1min: {100*(a-start)/(end-start):.0f}% av nedladdningen",flush=True)
        url = "https://api.kucoin.com/api/v1/market/candles?" + urlencode({
            "symbol": symbol, "type": "1min", "startAt": a, "endAt": b})
        data=cached_page(symbol,"1min",a,b,url,20)
        for x in data["data"]:
            t = int(x[0])
            if start <= t < end and t % 60 == 0:
                o, c, h, l, v = map(float, x[1:6])
                if all(math.isfinite(z) for z in (o,c,h,l,v)) and 0 < l <= min(o,c) <= max(o,c) <= h and v >= 0:
                    rows[t] = (t, o, h, l, c, v)
    coverage = len(rows) / ((end-start)//60)
    if coverage < .95:
        # Incomplete pages may be transient. Retry this coin on resume instead
        # of permanently reusing an incomplete cache.
        if CACHE_DIR is not None:
            for page_path in (CACHE_DIR/"pages"/symbol/"1min").glob("*.json.gz"):
                page_path.unlink()
        raise RuntimeError(f"{symbol}: only {coverage:.1%} candle coverage")
    print(f"{symbol}: {len(rows)} bars ({coverage:.1%})", flush=True)
    return rows

def aggregate(rows, minutes):
    if minutes == 1:
        return sorted(rows.values())
    step = minutes * 60
    result = []
    first = (rows.first if isinstance(rows,DiskCandles) else min(rows))//step*step
    last = (rows.last if isinstance(rows,DiskCandles) else max(rows))//step*step
    for t in range(first, last+1, step):
        group = [rows.get(t+i*60) for i in range(minutes)]
        if any(c is None for c in group):
            continue
        result.append((t, group[0][1], max(c[2] for c in group),
                       min(c[3] for c in group), group[-1][4],
                       sum(c[5] for c in group)))
    return result


def atr30(bars,i):
    if i<14: return None
    return sum(max(bars[k][2]-bars[k][3],
             abs(bars[k][2]-bars[k-1][4]),
             abs(bars[k][3]-bars[k-1][4])) for k in range(i-13,i+1))/14

def line_at(line,t):
    return line[1]+line[2]*(t-line[0])

def confirmed_pivots(bars,i,highs,lows):
    # A pivot is visible only after two following candles close.
    if i<4: return
    j=i-2
    if bars[i][0]-bars[i-4][0]!=4*STEP: return
    b=bars[j]
    neighbors=[bars[k] for k in (j-2,j-1,j+1,j+2)]
    if b[2]>max(x[2] for x in neighbors):
        highs.append((j,b[0],b[2]))
    if b[3]<min(x[3] for x in neighbors):
        lows.append((j,b[0],b[3]))

def fit_line(bars,pivots,i,kind,required,tol,earliest=0):
    # Candidate anchors and every touch are already confirmed.
    points=[p for p in pivots if max(i-240,earliest)<=p[0]<=i][-18:]
    if len(points)<required: return None
    best=None; best_score=None
    for aidx,a in enumerate(points[:-1]):
        for b in points[aidx+1:]:
            if b[0]-a[0]<4 or i-b[0]>96: continue
            slope=(b[2]-a[2])/(b[1]-a[1])
            if kind=="high" and slope>=0: continue
            if kind=="low" and slope<=0: continue
            line=(a[1],a[2],slope)
            touches=[p for p in points if p[0]>=a[0]
                     and abs(p[2]-line_at(line,p[1]))<=tol]
            count=len(touches)
            if count<required: continue
            # The entire line must hold, not just its anchor points.
            valid=True
            for k in range(a[0],i+1):
                t,o,h,l,c,v=bars[k]
                if k>a[0] and t-bars[k-1][0]!=STEP:
                    valid=False; break
                level=line_at(line,t)
                if (kind=="high" and h>level+tol) or (kind=="low" and l<level-tol):
                    valid=False; break
            if not valid: continue
            score=(count,touches[-1][0],b[0]-a[0])
            if best_score is None or score>best_score:
                best,best_score=line,score
    return best

def trendline_signals(bars, strict=False):
    highs=[]; lows=[]; out={2:{},3:{}}; armed=None
    counts={"breakouts":0,"failed_break":0,"no_safety_2_checks":0,"no_safety_3_checks":0,
            "signal2":0,"signal3":0}
    for i,bar in enumerate(bars):
        t,o,h,l,c,v=bar; at=t+STEP
        a=atr30(bars,i)
        if i<30 or a is None:
            confirmed_pivots(bars,i,highs,lows); continue
        tol=max(c*.001,a*.35)
        if armed is not None:
            level=line_at(armed["res"],t)
            if i-armed["i"]>48 or c<level-tol or bars[i-1][0]+STEP!=t:
                counts["failed_break"]+=1; armed=None
        if armed is None:
            # Resistance is fitted using data through the PREVIOUS close.
            # Pivots confirmed by the breakout candle are not eligible yet.
            prev_atr=atr30(bars,i-1)
            prev_tol=max(bars[i-1][4]*.001,prev_atr*.35)
            res=fit_line(bars,highs,i-1,"high",3,prev_tol)
            if res is not None:
                prev=bars[i-1]
                if (bars[i-1][0]+STEP==t and c>o and
                    prev[4]<=line_at(res,prev[0])+prev_tol and
                    c>line_at(res,t)+tol):
                    armed={"i":i,"res":res,"used":set()}
                    counts["breakouts"]+=1
        confirmed_pivots(bars,i,highs,lows)
        if armed is None or i-armed["i"]<2: continue
        # A safety line must be constructed from actual higher lows.
        for n in (2,3):
            if n in armed["used"]: continue
            safety=fit_line(bars,lows,i,"low",n,tol,max(0,armed["i"]-72))
            if safety is None:
                counts[f"no_safety_{n}_checks"]+=1; continue
            level=line_at(safety,t)
            # Retest of the safety line using one or more recent candles.
            touched=any(abs(bars[k][3]-line_at(safety,bars[k][0]))<=tol
                        for k in range(max(armed["i"]+1,i-2),i+1))
            if not (touched and c>o and c>bars[i-1][4]
                    and c>level and c>line_at(armed["res"],t)):
                continue
            buffer=max(c*.0005,a*.10)
            stop=line_at(safety,at)-buffer
            risk=(c-stop)/c
            # Entry must be close to a real safety line; never invent a stop.
            if not .003<=risk<=.025: continue
            if strict:
                # Separate hypothesis: a pullback over at least two closed bars,
                # a shallow touch near the safety line and a bullish reclaim.
                recent=bars[max(armed["i"]+1,i-4):i+1]
                if len(recent)<3: continue
                if not any(x[4]<x[1] for x in recent[:-1]): continue
                if not any(abs(x[3]-line_at(safety,x[0]))<=tol for x in recent[:-1]): continue
                if c>level+min(c*.006,a*.8): continue
                if risk>.012 or c-o<.20*a: continue
                if c>o+1.6*a or h-l>2.5*a: continue
                if any(x[4]<line_at(armed["res"],x[0])-tol for x in recent): continue
            out[n][at]=(c,safety,buffer,armed["res"])
            armed["used"].add(n); counts[f"signal{n}"]+=1
        if armed is not None and len(armed["used"])==2:
            armed=None
    return out,counts

def v7_resistance_candidates(bars, highs, i, tol, atr, required=3):
    """Three distinct descending swing highs, all confirmed before breakout."""
    prev=bars[i-1]; t,o,h,l,c,v=bars[i]
    points=[p for p in highs if i-240<=p[0]<i][-18:]
    candidates=[]
    for ai,a in enumerate(points[:-1]):
        for b in points[ai+1:]:
            if b[0]-a[0]<8 or i-b[0]>96 or a[2]-b[2]<.5*atr:
                continue
            line=(a[1],a[2],(b[2]-a[2])/(b[1]-a[1]))
            # Only consider an actual breakout of the pre-existing line.
            if not (prev[4]<=line_at(line,prev[0])+tol and
                    c>line_at(line,t)+tol and c>o and
                    c>prev[4]):
                continue
            middle=[p for p in points if a[0]+3<=p[0]<=b[0]-3
                    and a[2]>p[2]>b[2]
                    and abs(p[2]-line_at(line,p[1]))<=tol]
            if required==3 and not middle:
                continue
            mid=min(middle,key=lambda p:abs(p[2]-line_at(line,p[1]))) if middle else None
            if any(bars[k][0]-bars[k-1][0]!=STEP
                   or bars[k][2]>line_at(line,bars[k][0])+tol
                   for k in range(a[0]+1,i)):
                continue
            candidates.append((line,(a,mid,b) if required==3 else (a,b)))
    return sorted(candidates,key=lambda x:(x[1][-1][0],x[1][-1][0]-x[1][0][0]),reverse=True)


def v7_support(bars,lows,i,res,res_points,tol,atr,strict=True):
    """Freeze a real rising support line on the candle BEFORE breakout."""
    t=bars[i-1][0]
    points=[p for p in lows if max(i-240,res_points[0][0]-24)<=p[0]<i][-18:]
    best=None; best_score=None
    for ai,a in enumerate(points[:-1]):
        for b in points[ai+1:]:
            # Separate swing lows, not just two small candles on a flat floor.
            if b[0]-a[0]<4 or i-b[0]>48 or b[2]-a[2]<.35*atr:
                continue
            if strict and not any(a[0]<p[0]<b[0] for p in res_points):
                continue
            if not strict and not (a[0]<res_points[-1][0] and b[0]>res_points[0][0]):
                continue
            if max(x[2] for x in bars[a[0]+1:b[0]])-b[2]<.75*atr:
                continue
            line=(a[1],a[2],(b[2]-a[2])/(b[1]-a[1]))
            # Both boundaries must coexist, with a positive narrowing range.
            common=max(a[0],res_points[0][0])
            if i-common<5 or line_at(res,t)<=line_at(line,t):
                continue
            if any(bars[k][0]-bars[k-1][0]!=STEP
                   or bars[k][3]<line_at(line,bars[k][0])-tol
                   for k in range(a[0]+1,i)):
                continue
            if any(line_at(line,p[1])>=p[2] for p in res_points if p[0]>=a[0]):
                continue
            # The later low must already be in the shared resistance range.
            if b[2]>=line_at(res,b[1]):
                continue
            score=(b[0],b[0]-a[0])
            if best_score is None or score>best_score:
                best=(line,(a,b)); best_score=score
    return best


def v7_signals(bars):
    highs=[]; lows=[]; armed=None; out={}
    counts=dict(breakouts=0,no_prebreak_support=0,formed=0,invalidated=0,
                expired=0,signal=0)
    for i,bar in enumerate(bars):
        t,o,h,l,c,v=bar
        if i<30:
            confirmed_pivots(bars,i,highs,lows)
            continue
        atr=atr30(bars,i)
        if atr is None or atr<=0:
            armed=None
            confirmed_pivots(bars,i,highs,lows)
            continue
        if bars[i-1][0]+STEP!=t:
            armed=None
            confirmed_pivots(bars,i,highs,lows)
            continue
        at=t+STEP
        if armed is not None:
            res=armed["res"]; line=armed["line"]; buffer=armed["buffer"]
            level=line_at(line,t)
            # Do not replace the original safety line during the retest.
            if i-armed["i"]>48:
                counts["expired"]+=1; armed=None
            elif l*(1-HALF_SPREAD)<=level-buffer or c<line_at(res,t):
                counts["invalidated"]+=1; armed=None
            else:
                tol=max(c*.001,.35*atr)
                if c<bars[i-1][4] or c<o:
                    armed["pullback"]=True
                if (armed["pullback"] and abs(l-level)<=tol and
                    (not armed["touches"] or c<o or c<bars[i-1][4])):
                    armed["touches"].append((t,l))
                # Wait until a subsequent CLOSED candle actually turns up.
                if (i-armed["i"]>=2 and armed["touches"] and
                    armed["touches"][-1][0]<t and c>o and c>bars[i-1][4]
                    and c-o>=.15*atr and c>level
                    and c-level<=min(c*.006,.8*atr)
                    and .003<=(c-(line_at(line,at)-buffer))/c<=.012):
                    meta=dict(res_points=[(p[1],p[2]) for p in armed["res_points"]],
                              low_points=[(p[1],p[2]) for p in armed["low_points"]],
                              breakout=armed["breakout"],retests=list(armed["touches"]),
                              confirmed_before=armed["breakout"][0])
                    out[at]=(c,line,buffer,res,meta)
                    counts["signal"]+=1; armed=None
                    confirmed_pivots(bars,i,highs,lows)
                    continue
        if armed is None:
            # highs/lows here include ONLY pivots confirmed through i-1.
            a=atr30(bars,i-1)
            if a and a>0 and c>o and c>bars[i-1][4]:
                tol=max(bars[i-1][4]*.001,a*.35)
                candidates=v7_resistance_candidates(bars,highs,i,tol,a)
                if candidates:
                    counts["breakouts"]+=1
                for res,res_points in candidates:
                    support=v7_support(bars,lows,i,res,res_points,tol,a)
                    if support is None:
                        continue
                    line,low_points=support
                    buffer=max(bars[i-1][4]*.0005,a*.10)
                    if l*(1-HALF_SPREAD)<=line_at(line,t)-buffer:
                        continue
                    armed=dict(i=i,res=res,line=line,buffer=buffer,res_points=res_points,
                               low_points=low_points,breakout=(t,c),pullback=False,touches=[])
                    counts["formed"]+=1
                    break
                if candidates and armed is None:
                    counts["no_prebreak_support"]+=1
        confirmed_pivots(bars,i,highs,lows)
    return out,counts


def confirmed_low_updates(bars, right):
    """Causal, local 30m support lines: adjacent significant confirmed lows.

    Bars are timestamped at their open. A low becomes known only at the
    close of its right-hand confirmation bar(s).
    """
    updates = {}
    previous = None
    for i in range(14, len(bars)):
        j = i - right
        if j < 2:
            continue
        neighborhood = bars[j-2:i+1]
        if any(b[0]-a[0] != STEP for a,b in zip(neighborhood, neighborhood[1:])):
            previous = None
            continue
        low = bars[j][3]
        if any(b[3] <= low for k,b in enumerate(neighborhood) if k != 2):
            continue
        a = atr30(bars, i)
        if a is None or a <= 0:
            continue
        # A visible pullback followed by a rebound, rather than a tiny wiggle.
        if max(b[2] for b in bars[j-2:j])-low < .5*a:
            continue
        if max(b[4] for b in bars[j+1:i+1])-low < .35*a:
            continue
        current = (j, bars[j][0], low)
        old = previous
        previous = current
        if old is None:
            continue
        k,t0,p0 = old
        if j-k < 2 or j-k > 96 or low-p0 < .15*a:
            continue
        line = (t0, p0, (low-p0)/(current[1]-t0))
        buffer = max(bars[i][4]*.0005, a*.10)
        # Reject lines cutting down through candles between the two lows
        # or during confirmation. Same stop buffer as the existing entry.
        if any(bars[m][0]-bars[m-1][0]!=STEP for m in range(k+1,i+1)):
            continue
        if any(bars[m][3] < line_at(line,bars[m][0])-buffer
               for m in range(k,i+1)):
            continue
        at = bars[i][0]+STEP
        if line_at(line,at)-buffer >= bars[i][4]*(1-HALF_SPREAD):
            continue
        updates[at] = (line, buffer, current[1])
    return updates


def v8_signals(bars, required=3):
    """Same pre-breakout formation for direct, retest and hybrid entries."""
    highs=[]; lows=[]; armed=None
    out={k:{} for k in ("break","retest","hybrid")}
    counts=dict(breakouts=0,formed=0,no_support=0,invalidated=0,expired=0,
                direct=0,retest=0,hybrid_direct=0,hybrid_retest=0)
    def signal(a,c,t,kind,cap):
        meta=dict(res_points=[(p[1],p[2]) for p in a["res_points"]],
                  low_points=[(p[1],p[2]) for p in a["low_points"]],
                  breakout=a["breakout"],retests=list(a["touches"]),
                  entry_kind=kind,risk_cap=cap,required=required)
        return (c,a["line"],a["buffer"],a["res"],meta)
    for i,(t,o,h,l,c,v) in enumerate(bars):
        if i<30 or bars[i-1][0]+STEP!=t:
            armed=None
            confirmed_pivots(bars,i,highs,lows)
            continue
        atr=atr30(bars,i); at=t+STEP
        if not atr or atr<=0:
            armed=None; confirmed_pivots(bars,i,highs,lows); continue
        if armed is not None:
            res,line,buf=armed["res"],armed["line"],armed["buffer"]
            level=line_at(line,t)
            if i-armed["i"]>8:
                counts["expired"]+=1; armed=None
            elif l*(1-HALF_SPREAD)<=level-buf or c<line_at(res,t):
                counts["invalidated"]+=1; armed=None
            else:
                if c<bars[i-1][4] or c<o: armed["pullback"]=True
                if armed["pullback"] and abs(l-level)<=max(c*.0015,.65*atr):
                    armed["touches"].append((t,l))
                estimate=c*(1+COST)
                risk=(estimate-(line_at(line,at)-buf))/estimate
                if (i-armed["i"]>=2 and any(x[0]<t for x in armed["touches"])
                    and c>o and c>bars[i-1][4] and c>level
                    and c-level<=min(c*.010,1.25*atr) and .003<=risk<=.015):
                    out["retest"][at]=signal(armed,c,at,"retest",.015)
                    counts["retest"]+=1
                    if not armed["hybrid_direct"]:
                        out["hybrid"][at]=signal(armed,c,at,"retest",.015)
                        counts["hybrid_retest"]+=1
                    armed=None
                    confirmed_pivots(bars,i,highs,lows); continue
        if armed is None:
            a=atr30(bars,i-1)
            if a and a>0:
                tol=max(bars[i-1][4]*.001,a*.35)
                candidates=v7_resistance_candidates(bars,highs,i,tol,a,required)
                if candidates: counts["breakouts"]+=1
                for res,res_points in candidates:
                    support=v7_support(bars,lows,i,res,res_points,tol,a,strict=False)
                    if support is None: continue
                    line,low_points=support
                    buf=max(bars[i-1][4]*.0005,a*.10)
                    if l*(1-HALF_SPREAD)<=line_at(line,t)-buf: continue
                    armed=dict(i=i,res=res,line=line,buffer=buf,res_points=res_points,
                               low_points=low_points,breakout=(t,c),pullback=False,
                               touches=[],hybrid_direct=False)
                    counts["formed"]+=1
                    estimate=c*(1+COST)
                    risk=(estimate-(line_at(line,at)-buf))/estimate
                    if .003<=risk<=.025:
                        out["break"][at]=signal(armed,c,at,"breakout",.025)
                        counts["direct"]+=1
                    if .003<=risk<=.010:
                        out["hybrid"][at]=signal(armed,c,at,"breakout",.010)
                        armed["hybrid_direct"]=True; counts["hybrid_direct"]+=1
                    break
                if candidates and armed is None: counts["no_support"]+=1
        confirmed_pivots(bars,i,highs,lows)
    return out,counts


def structural_updates(bars,right):
    """Confirmed higher lows; consider multiple earlier structural anchors."""
    pivots=[]; updates={}
    for i in range(14,len(bars)):
        j=i-right
        neighborhood=bars[j-2:i+1]
        if len(neighborhood)!=3+right or any(b[0]-a[0]!=STEP for a,b in zip(neighborhood,neighborhood[1:])):
            pivots=[]; continue
        low=bars[j][3]
        if any(b[3]<=low for k,b in enumerate(neighborhood) if k!=2): continue
        a=atr30(bars,i)
        if not a or a<=0: continue
        if max(b[2] for b in bars[j-2:j])-low<.5*a: continue
        if max(b[4] for b in bars[j+1:i+1])-low<.35*a: continue
        current=(j,bars[j][0],low)
        buf=max(bars[i][4]*.0005,a*.10)
        at=bars[i][0]+STEP; choices=[]
        for k,t0,p0 in pivots:
            if not 3<=j-k<=96 or low-p0<.20*a: continue
            line=(t0,p0,(low-p0)/(current[1]-t0))
            if any(bars[m][0]-bars[m-1][0]!=STEP or bars[m][3]<line_at(line,bars[m][0])-buf
                   for m in range(k+1,i+1)): continue
            if line_at(line,at)-buf>=bars[i][4]*(1-HALF_SPREAD): continue
            choices.append((line,buf,current[1]))
        if choices: updates[at]=choices
        pivots=[p for p in pivots if j-p[0]<96]+[current]
    return updates


# V9: fixed multi-timeframe ancestry and independent exit policies.
TF = (("1week",604800),("1day",86400),("4hour",14400),("1hour",3600),("30min",1800))
HISTORY_DAYS=1095

def history_download(symbol, kind, seconds, start, end):
    rows={}
    for page,a in enumerate(range(start,end,1400*seconds),1):
        b=min(end,a+1400*seconds)
        if page==1 or page%20==0: print(f"{symbol} {kind}: {100*(a-start)/(end-start):.0f}% av nedladdningen",flush=True)
        url="https://api.kucoin.com/api/v1/market/candles?"+urlencode(
            dict(symbol=symbol,type=kind,startAt=a,endAt=b))
        payload=cached_page(symbol,kind,a,b,url,25)
        for x in payload["data"]:
            t=int(x[0]); o,c,h,l,v=map(float,x[1:6])
            if start<=t and t+seconds<=end and all(math.isfinite(z) for z in (o,c,h,l,v)) and 0<l<=min(o,c)<=max(o,c)<=h and v>=0:
                rows[t]=(t,o,h,l,c,v)
    if len(rows)<20:
        if CACHE_DIR is not None:
            for page_path in (CACHE_DIR/"pages"/symbol/kind).glob("*.json.gz"):
                page_path.unlink()
        raise RuntimeError(f"{symbol} {kind}: insufficient history ({len(rows)} bars)")
    print(f"{symbol}: {kind} {len(rows)} complete bars",flush=True)
    return sorted(rows.values())

def tf_atr(bs,i):
    if i<14: return 0
    return sum(max(bs[k][2]-bs[k][3],abs(bs[k][2]-bs[k-1][4]),abs(bs[k][3]-bs[k-1][4])) for k in range(i-13,i+1))/14

def pivot_at(bs,i,step,kind):
    if i<4 or bs[i][0]-bs[i-4][0]!=4*step: return None
    j=i-2; col=2 if kind=="high" else 3
    val=bs[j][col]; other=[bs[k][col] for k in (j-2,j-1,j+1,j+2)]
    if (kind=="high" and val>max(other)) or (kind=="low" and val<min(other)):
        return (j,bs[j][0],val)
    return None

def fit_inherited(bs,i,pivots,anchor,kind,required,step):
    """Only confirmed pivots and already closed bars. Parent anchor is mandatory on child tiers."""
    atr=tf_atr(bs,i)
    if atr<=0: return None
    tol=max(bs[i][4]*.001,atr*.35)
    pts=pivots[-45:]
    starts=([anchor] if anchor is not None else pts[:-1])
    sign=-1 if kind=="high" else 1
    col=2 if kind=="high" else 3
    best=None; score=None
    for a in starts:
        for b in reversed(pts):
            if b[0]-a[0]<4 or (b[2]-a[2])*sign<.25*atr: continue
            line=(a[1],a[2],(b[2]-a[2])/(b[1]-a[1]))
            hits=[a]
            for p in pts:
                if p[0]>=hits[-1][0]+3 and abs(p[2]-line_at(line,p[1]))<=tol:
                    hits.append(p)
            if len(hits)<required: continue
            # A candidate must not cut through price; all bars from anchor are checked.
            if bs[i][0]-bs[a[0]][0]!=(i-a[0])*step: continue
            if any((bs[k][col]-line_at(line,bs[k][0]))*(-sign)>tol for k in range(a[0]+1,i+1)):
                continue
            rank=(hits[-1][0],len(hits),b[0]-a[0])
            if score is None or rank>score:
                score=rank
                best=dict(line=line,touches=[(p[1],p[2]) for p in hits],step=step,buffer=max(bs[i][4]*.0005,atr*.1),tol=tol,confirmed=bs[i][0]+step)
    return best

def hierarchy(hist,kind,frames=TF):
    """Return causal snapshots. A missing child tier passes through its parent, never substitutes an unrelated line."""
    from bisect import bisect_left
    parent=[]; exits={}; all_tiers={}
    for kind_tf,step in frames:
        bs=hist[kind_tf]; ts=[b[0] for b in bs]
        pivots=[]; chain=[]; parent_chain=[]; current=None; inherited=None; pi=0
        snapshots=[]; breaks={}; prev=None
        for i,b in enumerate(bs):
            t,o,h,l,c,v=b; at=t+step
            # A break is evaluated against the line known before this candle.
            if current is not None and prev is not None and t-prev[0]==step:
                line=current["line"]; tol=current["tol"]
                if kind=="high" and prev[4]<=line_at(line,prev[0])+tol and c>line_at(line,t)+tol and c>o and c>prev[4]:
                    breaks[at]=(current, list(chain))
            prev=b
            changed=False
            while pi<len(parent) and parent[pi][0]<=at:
                pc=parent[pi][1]; pi+=1
                if pc!=parent_chain:
                    parent_chain=pc; changed=True
            if changed:
                inherited=None; current=None
                if parent_chain:
                    last=parent_chain[-1]; anchor_time=last["touches"][-1][0]
                    j=bisect_left(ts,anchor_time); k=bisect_left(ts,anchor_time+last["step"])
                    if j<k<=i+1 and ts[j]==anchor_time and ts[k-1]+step==anchor_time+last["step"] and k-j==last["step"]//step:
                        col=2 if kind=="high" else 3
                        ix=(max if kind=="high" else min)(range(j,k),key=lambda q:bs[q][col])
                        inherited=(ix,ts[ix],bs[ix][col])
            p=pivot_at(bs,i,step,kind)
            if p is not None: pivots.append(p)
            if (changed or p is not None) and (step==frames[0][1] or inherited is not None):
                candidate=fit_inherited(bs,i,pivots,inherited,kind,3 if kind=="high" else 2,step)
                if candidate is not None:
                    candidate["tf"]=kind_tf
                    if current is None or candidate["line"]!=current["line"] or candidate["touches"]!=current["touches"]:
                        current=candidate
            new_chain=parent_chain+([current] if current is not None else [])
            if new_chain!=chain:
                chain=new_chain; snapshots.append((at,list(chain)))
        parent=snapshots; all_tiers[kind_tf]=len(snapshots)
        if step==frames[-1][1]: exits=breaks
    return parent,exits,all_tiers

def v9_signals(hist):
    from bisect import bisect_right
    bs=hist["30min"]; ts=[b[0] for b in bs]
    _,breaks,rd=hierarchy(hist,"high")
    supports,_,sd=hierarchy(hist,"low")
    support_times=[x[0] for x in supports]
    out={"break":{},"retest":{}}; armed=None; used=set(); lows=[]
    counts=dict(resistance=rd,support=sd,breakouts=len(breaks),no_support=0,direct=0,retest=0)
    for i,b in enumerate(bs):
        t,o,h,l,c,v=b; at=t+STEP
        if i<30 or t-bs[i-1][0]!=STEP:
            armed=None; continue
        atr=tf_atr(bs,i)
        if not atr: continue
        def emit(a,kind,cap):
            m=dict(res_points=a["rp"],low_points=a["lp"],breakout=a["breakout"],retests=list(a["touches"]),entry_kind=kind,risk_cap=cap,required=3,resistance_chain=a["chain"],support_chain=a["sc"],support_source=a["support_source"])
            return (c,a["line"],a["buffer"],a["res"],m)
        if armed:
            level=line_at(armed["line"],t)
            if i-armed["i"]>8 or l*(1-HALF_SPREAD)<=level-armed["buffer"] or c<line_at(armed["res"],t):
                armed=None
            else:
                if c<bs[i-1][4] or c<o: armed["pullback"]=True
                if armed["pullback"] and abs(l-level)<=max(c*.0015,.65*atr):
                    armed["touches"].append((t,l))
                entry=c*(1+COST); risk=(entry-line_at(armed["line"],at)+armed["buffer"])/entry
                if i-armed["i"]>=2 and any(x[0]<t for x in armed["touches"]) and c>o and c>bs[i-1][4] and c>level and c-level<=min(c*.01,1.25*atr) and .003<=risk<=.015:
                    out["retest"][at]=emit(armed,"retest",.015); counts["retest"]+=1; armed=None
        if at in breaks:
            r,chain=breaks[at]
            key=tuple(r["line"])
            if key not in used and len(chain)>=2:
                used.add(key)
                res=r["line"]
                # support snapshot from BEFORE breakout. Prefer inherited 30m support,
                # else use the existing independent confirmed local rising support.
                si=bisect_right(support_times,t)-1
                sc=supports[si][1] if si>=0 else []
                sr=sc[-1] if sc and sc[-1]["step"]==STEP else None
                if sr and (t-sr["touches"][-1][0]>48*STEP or line_at(sr["line"],t)>=line_at(res,t)):
                    sr=None
                if sr:
                    last_i=bisect_right(ts,sr["touches"][-1][0])-1
                    if any(bb[3]*(1-HALF_SPREAD)<=line_at(sr["line"],bb[0])-sr["buffer"] for bb in bs[last_i+1:i+1]):
                        sr=None
                if sr:
                    line,buf,lp=sr["line"],sr["buffer"],sr["touches"]
                else:
                    rp=[]
                    for pt,price in r["touches"]:
                        j=bisect_right(ts,pt)-1
                        if j>=0 and ts[j]==pt: rp.append((j,pt,price))
                    local=v7_support(bs,lows,i,res,rp,max(bs[i-1][4]*.001,tf_atr(bs,i-1)*.35),tf_atr(bs,i-1),strict=False) if len(rp)>=2 else None
                    if local is None:
                        counts["no_support"]+=1; local=None
                    if local:
                        line,points=local; buf=max(bs[i-1][4]*.0005,tf_atr(bs,i-1)*.1); lp=[(p[1],p[2]) for p in points]
                    else: line=None
                if line is not None and l*(1-HALF_SPREAD)>line_at(line,t)-buf:
                    armed=dict(i=i,res=res,line=line,buffer=buf,rp=r["touches"],lp=lp,breakout=(t,c),touches=[],pullback=False,chain=chain,sc=sc,support_source="inherited_30m" if sr else "local_30m")
                    entry=c*(1+COST); risk=(entry-line_at(line,at)+buf)/entry
                    if .003<=risk<=.025:
                        out["break"][at]=emit(armed,"breakout",.025); counts["direct"]+=1
        p=pivot_at(bs,i,STEP,"low")
        if p: lows.append(p)
        lows=[p for p in lows if i-p[0]<=240]
    return out,counts

# V10: compare the endpoint of the inherited drawing, without changing its
# entry or exit rules between the three new models.
V10_PATHS={
    "A_1h": (101,102,TF[:4]),
    "B_30m": (103,104,TF),
    "C_4h_30m": (105,106,TF[2:]),
}
V10_NAMES={n:f"v10_{key}_{kind}" for key,(a,b,_) in V10_PATHS.items()
           for n,kind in ((a,"break"),(b,"retest"))}

def active_support(bs,i,step,res,sr,lows,tf):
    """Select support known before the breakout. Never carry a broken line
    forward as an active safety line. Fresh local support is an explicit reset."""
    t=bs[i][0]
    atr=tf_atr(bs,i-1)
    if not atr: return None,None,"no_atr"
    def valid(q):
        line=q["line"]; last=q["touches"][-1][0]
        if line[2]<=0 or t-last>48*step or line_at(line,t)>=line_at(res,t):
            return False
        recent=[b for b in bs[max(0,i-96):i+1] if b[0]>last]
        if not recent or recent[0][0]!=last+step or recent[-1][0]!=t:
            return False
        return all(b[0]-a[0]==step for a,b in zip(recent,recent[1:])) and all(
            b[3]*(1-HALF_SPREAD)>line_at(line,b[0])-q["buffer"] for b in recent)
    if sr and valid(sr): return sr,"inherited",None
    # Use confirmed recent lows only; select the freshest unbroken rising line.
    pts=[p for p in lows if i-96<=p[0]<i]
    tol=max(bs[i-1][4]*.001,atr*.35)
    buf=max(bs[i-1][4]*.0005,atr*.1)
    best=None; rank=None
    for j,a in enumerate(pts):
        for b in pts[j+1:]:
            if b[0]-a[0]<3 or b[2]-a[2]<.25*atr: continue
            line=(a[1],a[2],(b[2]-a[2])/(b[1]-a[1]))
            if bs[i][0]-bs[a[0]][0]!=(i-a[0])*step: continue
            if any(z[3]*(1-HALF_SPREAD)<=line_at(line,z[0])-buf for z in bs[a[0]+1:i+1]): continue
            hits=[(a[1],a[2]),(b[1],b[2])]
            for p in pts[j+1:]:
                if p[1]>=hits[-1][0]+3*step and abs(p[2]-line_at(line,p[1]))<=tol: hits.append((p[1],p[2]))
            q=dict(line=line,touches=hits,step=step,buffer=buf,tol=tol,confirmed=t,tf=tf)
            if not valid(q): continue
            r=(hits[-1][0],len(hits),b[0]-a[0])
            if rank is None or r>rank: best,rank=q,r
    return (best,"local_reset",None) if best else (None,None,"no_active_rising_support")

def v10_signals(hist,frames,model,rejections,start,end,cache=None):
    from bisect import bisect_right
    from collections import Counter
    tf,step=frames[-1]; bs=hist[tf]
    if cache is None: cache={}
    def get(kind):
        key=(kind,tuple(frames))
        if key not in cache: cache[key]=hierarchy(hist,kind,frames)
        return cache[key]
    _,breaks,rd=get("high")
    supports,_,sd=get("low")
    times=[x[0] for x in supports]
    out={"break":{},"retest":{}}; armed=None; used=set(); lows=[]
    counts=Counter()
    def reject(at,stage,reason,origin=None):
        if start<=at<end:
            counts[stage+":"+reason]+=1
            rejections.append(dict(time=stamp(at),model=model,stage=stage,reason=reason,
                                   breakout_time=stamp(origin) if origin is not None else ""))
    def emit(a,kind,cap,c):
        meta=dict(res_points=a["rp"],low_points=a["lp"],breakout=a["breakout"],
            retests=list(a["touches"]),entry_kind=kind,risk_cap=cap,required=3,
            resistance_chain=a["chain"],support_chain=a["sc"],support_source=a["source"],
            signal_step=step,signal_tf=tf)
        return (c,a["line"],a["buffer"],a["res"],meta)
    for i,b in enumerate(bs):
        t,o,h,l,c,v=b; at=t+step
        if i>=30 and t-bs[i-1][0]==step:
            atr=tf_atr(bs,i)
            if armed:
                a=armed; lev=line_at(a["line"],t)
                reason=None
                if at-a["at"]>86400:
                    reason="timeout_no_pullback" if not a["pullback"] else "timeout_no_touch" if not a["touches"] else "timeout_no_valid_rebound"
                elif l*(1-HALF_SPREAD)<=line_at(a["line"],t+step)-a["buffer"]: reason="safety_broken"
                elif c<line_at(a["res"],t): reason="closed_below_resistance"
                if reason:
                    reject(at,"retest",reason,a["at"]); armed=None
                else:
                    if c<bs[i-1][4] or c<o: a["pullback"]=True
                    if a["pullback"] and abs(l-lev)<=max(c*.0015,.65*atr):
                        a["touches"].append((t,l))
                    if i-a["i"]>=2 and any(x[0]<t for x in a["touches"]) and c>o and c>bs[i-1][4] and c>lev:
                        entry=c*(1+COST); risk=(entry-line_at(a["line"],at)+a["buffer"])/entry
                        if c-lev>min(c*.01,1.25*atr): reject(at,"retest_candidate","too_far_from_safety",a["at"])
                        elif not .003<=risk<=.015: reject(at,"retest_candidate","risk_outside_0.3_to_1.5_pct",a["at"])
                        else:
                            out["retest"][at]=emit(a,"retest",.015,c)
                            if start<=at<end: counts["retest_emitted"]+=1
                            armed=None
            if at in breaks:
                r,chain=breaks[at]
                key=tuple(r["line"])
                if start<=at<end: counts["breakout_seen"]+=1
                if key in used: reject(at,"breakout","line_already_used",at)
                elif len(chain)<2: reject(at,"breakout","missing_inherited_resistance",at)
                else:
                    used.add(key)
                    res=r["line"]
                    si=bisect_right(times,t)-1
                    sc=supports[si][1] if si>=0 else []
                    sr=sc[-1] if sc and sc[-1]["step"]==step else None
                    q,source,reason=active_support(bs,i,step,res,sr,lows,tf)
                    if q is None: reject(at,"breakout",reason,at)
                    else:
                        if armed: reject(at,"retest","superseded_by_new_breakout",armed["at"])
                        armed=dict(i=i,at=at,res=res,line=q["line"],buffer=q["buffer"],rp=r["touches"],lp=q["touches"],
                                  breakout=(t,c),touches=[],pullback=False,chain=chain,
                                  sc=sc if source=="inherited" else [q],source=source+"_"+tf)
                        entry=c*(1+COST); risk=(entry-line_at(q["line"],at)+q["buffer"])/entry
                        if .003<=risk<=.025:
                            out["break"][at]=emit(armed,"breakout",.025,c)
                            if start<=at<end: counts["break_emitted"]+=1
                        else: reject(at,"direct_candidate","risk_outside_0.3_to_2.5_pct",at)
        elif armed:
            reject(at,"retest","missing_candle",armed["at"]); armed=None
        p=pivot_at(bs,i,step,"low")
        if p: lows.append(p)
        lows=[p for p in lows if i-p[0]<=96]
    if armed: reject(min(end-1,bs[-1][0]+step),"retest","end_of_data",armed["at"])
    return out,dict(resistance=rd,support=sd,counts=dict(counts),signal_tf=tf)

# V11: independent 30m formations, strict wick geometry and causal pivots.
# Prices are compared at the candle's opening timestamp, as in the chart.
V11_SLOPES=(0.5,1.0,2.0)  # percentage of anchor price per 24h
V11_LOOKBACK=240           # 5 days of 30m bars, fixed before the test
V11_NAMES={111+2*j+k:f"v11_{str(s).replace('.','p')}_{kind}"
           for j,s in enumerate(V11_SLOPES) for k,kind in enumerate(("break","retest"))}
VARIANTS=[("v9_break_direct",91,"v9_direct")]

def line_eps(price):
    # Floating point rounding only; NOT a price/ATR tolerance.
    return max(abs(price)*1e-10,1e-14)

def strict_geometry(bs,line,a,b,kind,step=STEP):
    if a<0 or b<a or bs[b][0]-bs[a][0]!=(b-a)*step:
        return False
    col=2 if kind=="high" else 3
    for j in range(a,b+1):
        if j>a and bs[j][0]-bs[j-1][0]!=step: return False
        level=line_at(line,bs[j][0])
        delta=bs[j][col]-level
        if (delta if kind=="high" else -delta)>line_eps(level): return False
    return True

def slope_day(line):
    return 100*line[2]*86400/line[1]

def v11_resistance(bs,pts,i,step=STEP):
    """Build every eligible line from confirmed pivots, not just one long line.
    Contact tolerance is one-sided: a wick ABOVE a line is always invalid."""
    atr=tf_atr(bs,i)
    if atr<=0: return {}
    tol=max(bs[i][4]*.001,atr*.35)
    result={}
    for k,a in enumerate(pts[:-2]):
        for b in pts[k+1:]:
            if b[0]-a[0]<3 or b[2]>=a[2]: continue
            line=(a[1],a[2],(b[2]-a[2])/(b[1]-a[1]))
            hits=[]
            for p in pts[k:]:
                d=line_at(line,p[1])-p[2]
                if -line_eps(p[2])<=d<=tol and (not hits or p[0]-hits[-1][0]>=3):
                    hits.append(p)
            if len(hits)<3 or hits[-1][0]-a[0]<6: continue
            if not strict_geometry(bs,line,a[0],i,"high",step): continue
            result[line]=dict(line=line,touches=[(p[1],p[2]) for p in hits],step=step,
                              tf="30min",confirmed=bs[i][0]+step,tol=tol,anchor_i=a[0])
    return result

def v11_support(bs,lows,i,r,min_slope,step=STEP):
    # Formation is defined by the resistance anchor up to just before the
    # breakout. Do not select a convenient later low to make the setup pass.
    a=r["anchor_i"]
    if i<=a or bs[i][0]-bs[a][0]!=(i-a)*step: return None,"missing_candle"
    low_i=min(range(a,i),key=lambda j:bs[j][3])
    start=bs[low_i]
    if not any(p[0]==low_i for p in lows): return None,"formation_low_unconfirmed"
    atr=tf_atr(bs,i-1)
    if atr<=0: return None,"no_atr"
    buf=0.0  # V11: no tolerance below the safety line for the actual bid stop.
    valid=[]; flat=False
    for b in lows:
        if b[0]-low_i<3 or b[0]>=i or b[2]<=start[3]: continue
        line=(start[0],start[3],(b[2]-start[3])/(b[1]-start[0]))
        if not strict_geometry(bs,line,low_i,i,"low",step): continue
        if line_at(line,bs[i][0])>=line_at(r["line"],bs[i][0]): continue
        if slope_day(line)<min_slope:
            flat=True; continue
        valid.append(dict(line=line,touches=[(start[0],start[3]),(b[1],b[2])],
                          step=step,tf="30min",buffer=buf,confirmed=bs[i][0],
                          slope_pct_day=slope_day(line)))
    if not valid: return None,"support_too_flat" if flat else "no_unbroken_support_from_low"
    # Steepest valid support, rather than a line that cuts through candles.
    return max(valid,key=lambda q:(q["line"][2],q["touches"][-1][0])),None

def v11_signals(bs,start,end,rejections):
    from collections import Counter
    highs=[]; lows=[]; active={}; armed={s:[] for s in V11_SLOPES}
    out={n:{} for n in V11_NAMES}; counts=Counter()
    def reject(s,at,stage,reason,origin=None):
        if start<=at<end:
            counts[f"{s}:{stage}:{reason}"]+=1
            rejections.append(dict(time=stamp(at),model="v11_geometry" if s=="all" else f"v11_{str(s).replace('.','p')}",
                stage=stage,reason=reason,breakout_time=stamp(origin) if origin is not None else ""))
    def emit(a,kind,cap,c,s):
        r,q=a["r"],a["q"]
        meta=dict(res_points=r["touches"],low_points=q["touches"],breakout=a["breakout"],
            retests=list(a["touches"]),entry_kind=kind,risk_cap=cap,required=3,
            resistance_chain=[r],support_chain=[q],support_source="v11_formation_low",
            signal_step=STEP,signal_tf="30min",support_slope_pct_day=q["slope_pct_day"],
            min_support_slope_pct_day=s)
        return (c,q["line"],q["buffer"],r["line"],meta)
    for i,b in enumerate(bs):
        t,o,h,l,c,v=b; at=t+STEP
        if i and t-bs[i-1][0]!=STEP:
            active={}; highs=[]; lows=[]; armed={s:[] for s in V11_SLOPES}
        if i<14: continue
        atr=tf_atr(bs,i)
        if atr<=0: continue
        # Consume all broken lines before confirming new pivots. A line cannot
        # be created using the current breakout candle or a future pivot.
        breaks=[]
        for key,r in list(active.items()):
            level=line_at(key,t)
            if i-r["anchor_i"]>V11_LOOKBACK:
                del active[key]; continue
            if h>level+line_eps(level):
                del active[key]
                if c>level+line_eps(level):
                    breaks.append(r)
                else:
                    reject("all",at,"resistance","wick_broken_redraw",at)
        breaks.sort(key=lambda r:(slope_day(r["line"]),-len(r["touches"]),-r["touches"][-1][0]))
        lp=pivot_at(bs,i,STEP,"low")
        # Process already armed retests: require pullback, actual touch,
        # confirmed higher low and a later close above the rebound swing high.
        for j,s in enumerate(V11_SLOPES):
            kept=[]; emitted=False
            for a in armed[s]:
                q,r=a["q"],a["r"]; level=line_at(q["line"],t)
                reason=None
                if at-a["at"]>86400: reason="timeout_no_confirmed_retest"
                elif l<level-line_eps(level): reason="safety_wick_broken"
                elif c<line_at(r["line"],t)-line_eps(c): reason="closed_below_resistance"
                if reason:
                    reject(s,at,"retest",reason,a["at"]); continue
                if a.get("pivot") and l<a["pivot"][2]-line_eps(l):
                    a.pop("pivot",None); a.pop("rebound_high",None); a.pop("confirmed_i",None)
                if c<o or c<bs[i-1][4]: a["pullback"]=True
                if a["pullback"] and l-level<=max(c*.0015,.65*atr):
                    a["touches"].append((t,l))
                # A confirmed pullback pivot must itself have touched the
                # safety zone, and must be higher than S2.
                if lp and lp[0]>a["i"] and lp[2]>q["touches"][-1][1] and any(x[0]==lp[1] for x in a["touches"]):
                    a["pivot"]=lp
                    a["rebound_high"]=max(x[2] for x in bs[lp[0]+1:i+1])
                    a["confirmed_i"]=i
                if a.get("pivot") and i>a["confirmed_i"] and c>a["rebound_high"] and c>o and not emitted:
                    entry=c*(1+COST); risk=(entry-line_at(q["line"],at)+q["buffer"])/entry
                    if c-level>min(c*.01,1.25*atr):
                        reject(s,at,"retest_candidate","too_far_from_safety",a["at"])
                    elif not .003<=risk<=.015:
                        reject(s,at,"retest_candidate","risk_outside_0.3_to_1.5_pct",a["at"])
                    else:
                        out[112+2*j][at]=emit(a,"retest",.015,c,s)
                        if start<=at<end: counts[f"{s}:retest_emitted"]+=1
                        emitted=True; continue
                kept.append(a)
            armed[s]=kept
            used_direct=False
            # Multiple independent broken resistances may arm retests.
            # For direct entries, prefer steepest qualifying line at this close.
            for r in breaks:
                q,reason=v11_support(bs,lows,i,r,s)
                if q is None:
                    reject(s,at,"breakout",reason,at); continue
                a=dict(i=i,at=at,r=r,q=q,breakout=(t,c),touches=[],pullback=False)
                armed[s].append(a)
                entry=c*(1+COST); risk=(entry-line_at(q["line"],at)+q["buffer"])/entry
                if not .003<=risk<=.025:
                    reject(s,at,"direct_candidate","risk_outside_0.3_to_2.5_pct",at)
                elif not used_direct:
                    out[111+2*j][at]=emit(a,"breakout",.025,c,s)
                    if start<=at<end: counts[f"{s}:break_emitted"]+=1
                    used_direct=True
        hp=pivot_at(bs,i,STEP,"high")
        if lp: lows.append(lp)
        lows=[p for p in lows if i-p[0]<=V11_LOOKBACK]
        highs=[p for p in highs if i-p[0]<=V11_LOOKBACK]
        if hp:
            highs.append(hp)
            # Replace on full recomputation: no resurrection of penetrated lines.
            active=v11_resistance(bs,highs,i)
    return out,dict(counts)

def v11_redraw(bs,ix,p,pivot):
    """Keep the original S1; revalidate every intervening completed wick."""
    from bisect import bisect_left
    if not pivot or pivot[1]<=p["last_anchor"] or pivot[1]<p["time"]: return None
    t0,p0,_=p["original"]
    a=bisect_left(bs,t0,key=lambda b:b[0])
    if a>=len(bs) or bs[a][0]!=t0 or pivot[2]<=p0 or pivot[1]<=t0: return None
    line=(t0,p0,(pivot[2]-p0)/(pivot[1]-t0))
    if line[2]<=p["line"][2] or not strict_geometry(bs,line,a,ix,"low"): return None
    return line,p["buffer"],pivot[1]


# V12: same 5% net lock and direct-stop simulator as V9. Local formations
# use strict wick geometry; retests use a separate, causal candle stream.
V12_NAMES={121:"v12_A_30m_break",122:"v12_B_30m_retest",
           123:"v12_C_30m_15m_retest",124:"v12_D_1h_15m_retest"}
V15_NAMES={151:"v15_v9_no_lock",152:"v15_contact_1atr",153:"v15_contact_2atr",154:"v15_contact_1atr_accel10"}
VARIANTS.extend((name,n,"v9_direct") for n,name in V15_NAMES.items())
V12_MIN_SLOPE=1.0 # percent per day, fixed research assumption
V12_LOOKBACK_HOURS=120

def v12_formations(bs,step,log):
    highs=[]; lows=[]; active={}; out={}
    lookback=V12_LOOKBACK_HOURS*3600//step
    for i,b in enumerate(bs):
        t,o,h,l,c,v=b; at=t+step
        if i and t-bs[i-1][0]!=step:
            highs=[]; lows=[]; active={}
        if i<14: continue
        lp=pivot_at(bs,i,step,"low")
        if lp: lows.append(lp)
        lows=[p for p in lows if i-p[0]<=lookback]
        highs=[p for p in highs if i-p[0]<=lookback]
        breaks=[]
        for key,r in list(active.items()):
            if i-r["anchor_i"]>lookback:
                del active[key]; continue
            level=line_at(key,t)
            if h<=level+line_eps(level): continue
            del active[key]  # once penetrated, never reuse the old straight line
            if c>level+line_eps(level) and c>o and c>bs[i-1][4]:
                breaks.append(r)
            else:
                log(at,"resistance","wick_or_weak_close_redraw",at)
        # Prefer earlier/steeper valid breakout geometry; most recent touch
        # breaks ties. Separate line candidates do not produce duplicate fills.
        breaks.sort(key=lambda r:(slope_day(r["line"]),-r["touches"][-1][0],-len(r["touches"])))
        for r in breaks:
            q,reason=v11_support(bs,lows,i,r,V12_MIN_SLOPE,step)
            if q is None:
                log(at,"breakout",reason,at); continue
            # At the actual decision time the projected support must still
            # be below price. A triangular line intersection is not a setup.
            if line_at(q["line"],at)>=c:
                log(at,"breakout","support_above_close",at); continue
            r=dict(r,tf="30min" if step==1800 else "1hour")
            q=dict(q,tf=r["tf"],confirmed=at)
            out[at]=dict(r=r,q=q,at=at,breakout=(t,c),step=step)
            break
        hp=pivot_at(bs,i,step,"high")
        if hp:
            highs.append(hp)
            # Strict check includes every wick to this close: a previously
            # invalidated line cannot be resurrected by a future pivot.
            active=v11_resistance(bs,highs,i,step)
    return out

def v12_emit(a,kind,c,touches,entry_step):
    r,q=a["r"],a["q"]
    meta=dict(res_points=r["touches"],low_points=q["touches"],
        breakout=a["breakout"],retests=list(touches),entry_kind=kind,
        risk_cap=.025 if kind=="breakout" else .015,required=3,
        resistance_chain=[r],support_chain=[q],support_source="v12_formation_low",
        signal_step=a["step"],signal_tf=r["tf"],entry_step=entry_step,
        support_slope_pct_day=q["slope_pct_day"],min_support_slope_pct_day=V12_MIN_SLOPE)
    return (c,q["line"],q["buffer"],r["line"],meta)

def v12_retests(bs,step,formations,log):
    out={}; armed=None; prev=None
    for i,b in enumerate(bs):
        t,o,h,l,c,v=b; at=t+step
        # Process only candles AFTER breakout close; never treat the breakout
        # candle itself (or its 15m subdivisions) as retest confirmation.
        if armed and t>=armed["at"]:
            a=armed; q,r=a["q"],a["r"]
            level=line_at(q["line"],t)
            reason=None
            if prev is None or t-prev[0]!=step: reason="missing_candle"
            elif at-a["at"]>86400: reason="timeout_no_confirmed_retest"
            elif l<level-line_eps(level): reason="safety_wick_broken"
            elif c<line_at(r["line"],t)-line_eps(c): reason="closed_below_resistance"
            if reason:
                log(at,"retest",reason,a["at"]); armed=None
            else:
                atr=tf_atr(bs,i)
                a["bars"]+=1
                if c<o or c<prev[4]: a["pullback"]=True
                if atr>0 and a["pullback"] and l-level<=max(c*.0015,.65*atr):
                    a["touches"].append((t,l))
                # V9-style earlier reversal: prior touch + distinct bullish
                # close above previous close, not a delayed two-right pivot.
                if (atr>0 and a["bars"]>=2 and any(pt<t for pt,_ in a["touches"])
                    and c>o and c>prev[4] and c>line_at(q["line"],at)):
                    entry=c*(1+COST)
                    risk=(entry-line_at(q["line"],at)+q["buffer"])/entry
                    if c-level>min(c*.01,1.25*atr):
                        log(at,"retest_candidate","too_far_from_safety",a["at"])
                    elif not .003<=risk<=.015:
                        log(at,"retest_candidate","risk_outside_0.3_to_1.5_pct",a["at"])
                    else:
                        out[at]=v12_emit(a,"retest",c,a["touches"],step); armed=None
        if at in formations:
            if armed: log(at,"retest","superseded_by_new_breakout",armed["at"])
            armed=dict(formations[at],bars=0,pullback=False,touches=[])
        prev=b
    return out

def v12_signals(bs30,bs15,bs60,start,end,rejections):
    from collections import Counter
    counts=Counter()
    def logger(model):
        def log(at,stage,reason,origin):
            if start<=at<end:
                counts[f"{model}:{stage}:{reason}"]+=1
                rejections.append(dict(time=stamp(at),model=model,stage=stage,
                    reason=reason,breakout_time=stamp(origin)))
        return log
    f30=v12_formations(bs30,1800,logger("v12_geometry_30m"))
    f60=v12_formations(bs60,3600,logger("v12_geometry_1h"))
    direct={}
    for at,a in f30.items():
        c=a["breakout"][1]; entry=c*(1+COST)
        risk=(entry-line_at(a["q"]["line"],at))/entry
        if .003<=risk<=.025: direct[at]=v12_emit(a,"breakout",c,[],1800)
        else: logger(V12_NAMES[121])(at,"direct_candidate","risk_outside_0.3_to_2.5_pct",at)
    out={121:direct,122:v12_retests(bs30,1800,f30,logger(V12_NAMES[122])),
         123:v12_retests(bs15,900,f30,logger(V12_NAMES[123])),
         124:v12_retests(bs15,900,f60,logger(V12_NAMES[124]))}
    for n,ss in out.items(): counts[V12_NAMES[n]+":emitted"]=sum(start<=t<end for t in ss)
    return out,dict(counts)

def v12_redraw(bs,ix,p,pivot,known_lows):
    # Allow a new segment starting at the latest active S2 OR a later,
    # already confirmed low. Never redraw through intervening wick lows.
    from bisect import bisect_left
    if not pivot or pivot[1]<=p["last_anchor"] or pivot[1]<p["time"]: return None
    t=bs[ix][0]+STEP
    candidates=[]
    anchors=[(None,p["last_anchor"],p["anchor_price"])]
    anchors.extend(q for q in known_lows if p["last_anchor"]<q[1]<pivot[1] and q[1]>=p["time"])
    for _,t0,p0 in anchors:
        a=bisect_left(bs,t0,key=lambda b:b[0])
        if a>=len(bs) or bs[a][0]!=t0 or pivot[2]<=p0 or pivot[1]-t0<2*STEP: continue
        # The original S2 of a 1h setup may be the minimum of the second
        # 30m candle; use the actual matching low, not a fabricated anchor.
        if abs(bs[a][3]-p0)>line_eps(p0):
            if a+1>=pivot[0] or bs[a+1][0]!=t0+STEP or abs(bs[a+1][3]-p0)>line_eps(p0): continue
            a+=1; t0=bs[a][0]
        if pivot[1]<=t0: continue
        line=(t0,p0,(pivot[2]-p0)/(pivot[1]-t0))
        if not strict_geometry(bs,line,a,ix,"low",STEP): continue
        level=line_at(line,t)-p["buffer"]
        if level>max(p["stop"],line_at(p["line"],t)-p["buffer"]):
            candidates.append((level,line,p["buffer"],pivot[1]))
    if not candidates: return None
    _,line,buf,pt=max(candidates,key=lambda x:x[0])
    return line,buf,pt


# V15: contact detection is NOT a geometric tolerance. A candidate starts
# exactly on the previous line. All 30m wick lows must respect the new line.
CONTACT_ATR=0.10
ACCEL_NET_PCT=10.0

def v15_contact_redraw(bs,ix,p,known_lows,separation=1.0):
    """Last genuine contact on parent -> confirmed higher low -> continuation.
    Use completed 30m candles only; no retrospective activation.
    Distance in ATR is measured at the new pivot, not by a future high.
    """
    from bisect import bisect_left
    if ix<14: return None
    t=bs[ix][0]+STEP
    parent=p["line"]
    eligible=[q for q in known_lows if max(p["last_anchor"]+STEP,p["time"],
                p.get("warning_blocked_until",0)+STEP)<=q[1]
              and q[0]+2<=ix and bs[q[0]][0]==q[1]]
    if not eligible: return None
    j,pt,pl=eligible[-1]
    atr=tf_atr(bs,j)
    if atr<=0 or pl<=p["anchor_price"]: return None
    if pl-line_at(parent,pt)<separation*atr: return None
    first=bisect_left(bs,p["last_anchor"],key=lambda b:b[0])
    # Choose the latest contact, not the most convenient anchor for the fit.
    # A wick may sit just ABOVE the parent; the new line begins ON the parent.
    a=None
    for k in range(j-1,first-1,-1):
        parent_y=line_at(parent,bs[k][0])
        delta=bs[k][3]-parent_y
        contact_atr=tf_atr(bs,k)
        if -line_eps(parent_y)<=delta<=max(line_eps(parent_y),CONTACT_ATR*contact_atr):
            a=k
            break
    if a is None or j-a<4 or j-a<2: return None
    t0=bs[a][0]; p0=line_at(parent,t0)
    if pl<=p0 or bs[ix][0]-t0!=(ix-a)*STEP: return None
    # Wait until price actually leaves the parent, makes its pullback, and
    # a closed candle takes out the preceding swing high.
    peak=max(b[2] for b in bs[a:j])
    if bs[ix][4]<=peak+line_eps(peak): return None
    if bs[ix][4]-line_at(parent,bs[ix][0])<separation*atr: return None
    line=(t0,p0,(pl-p0)/(pt-t0))
    if line[2]<=parent[2]: return None
    if not strict_geometry(bs,line,a,ix,"low",STEP): return None
    level=line_at(line,t)-p["buffer"]
    if level<=max(p["stop"],line_at(parent,t)-p["buffer"]): return None
    return line,p["buffer"],pt

def v15_activate(p,candidate,t):
    line,buf,pt=candidate
    p["line"],p["buffer"],p["last_anchor"]=line,buf,pt
    p["anchor_price"]=line_at(line,pt)
    p["segments"].append((t,line,buf))
    p["stop"]=max(p["stop"],line_at(line,t)-buf)

def v15_warning_end(p,t,reason):
    w=p.pop("warning",None)
    if w is None: return
    p["warning_history"][-1][3]=t
    p["warning_history"][-1][4]=reason
    if reason=="broken":
        p["warning_blocked_until"]=max(p.get("warning_blocked_until",0),w[2])
    if reason=="promoted": p["warning_promotions"]+=1

def v15_manage_warning(p,t,bid_o,raw_o):
    """Only completed previous minute MFE may enable the acceleration stop."""
    w=p.get("warning")
    if w is None: return
    level=line_at(w[0],t)
    if raw_o<level-line_eps(level):
        v15_warning_end(p,t,"broken")
    elif p["accel_armed"] and p["stop"]<level-w[1]<bid_o:
        v15_warning_end(p,t,"promoted")
        v15_activate(p,w,t)


def flag_ok(bs,i,entry_time,floor):
    """Causal provisional bull flag: impulse, shallow consolidation, declining range/volume."""
    if i<9: return False
    seq=bs[i-9:i+1]
    if any(b[0]-a[0]!=STEP for a,b in zip(seq,seq[1:])) or seq[0][0]<entry_time: return False
    impulse=seq[:5]; flag=seq[5:]
    atr=tf_atr(bs,i)
    peak=max(b[2] for b in impulse); base=min(b[3] for b in impulse)
    move=peak-base
    if not atr or move<max(2*atr,base*.008) or impulse[-1][4]-impulse[0][1]<.50*move: return False
    if min(b[3]*(1-HALF_SPREAD) for b in flag)<=floor: return False
    if peak-min(b[3] for b in flag)>.50*move: return False
    if max(b[2] for b in flag)>peak+.25*atr or flag[-1][4]>flag[0][4]+.3*atr: return False
    if sum(b[2]-b[3] for b in flag)>sum(b[2]-b[3] for b in impulse)*.85: return False
    if sum(b[5] for b in flag)>sum(b[5] for b in impulse)*.85: return False
    return True

def net_mark(entry,raw):
    return 100*((raw*(1-COST)/entry)*(1-FEE)-1-FEE)


def net_lock_bid(entry, net_pct):
    # The simulator triggers on bid, then applies the remaining exit slippage.
    # Invert net_mark exactly (including entry fee, exit fee and spread).
    raw=entry*(1+FEE+net_pct/100)/((1-COST)*(1-FEE))
    return raw*(1-HALF_SPREAD)


def record_stop(p,t):
    if not p["stop_path"] or p["stop"]!=p["stop_path"][-1][1]:
        p["stop_path"].append((t,p["stop"]))


def entry_prices(n,sig,bar,t):
    c,line,buffer,res=sig[:4]
    meta=sig[4] if len(sig)>4 else None
    entry=bar[1]*(1+COST); stop=line_at(line,t)-buffer
    cap=meta["risk_cap"] if n>=81 else .012 if n in (4,7) else .025
    if n>=81 or n==7:
        if meta is None or bar[1]*(1-HALF_SPREAD)<=stop: return None
    if n in V12_NAMES and bar[1]<line_at(line,t)-line_eps(bar[1]): return None
    if abs(entry/c-1)>.003 or not .003<=(entry-stop)/entry<=cap: return None
    return entry,stop


def simulate(data,signals,variant,label,start,end,stake,maxpos,chart_items=None,rejections=None):
    name,n,mode=variant
    positions={}; trades=[]; cooldown={}
    symbols=list(data)
    # A candle-close exit is permitted only on complete 30m candles.
    bars30={s:(data[s].bars30 if isinstance(data[s],DiskCandles) and data[s].bars30 is not None else aggregate(data[s],30)) for s in symbols}
    complete={s:{b[0]+STEP for b in bars30[s]} for s in symbols}
    # Index only confirmed pivots available at each close. No future pivots.
    updates={}
    if mode=="dynamic":
        for sym,bs in bars30.items():
            hs=[]; ls=[]; upd={}
            for i,b in enumerate(bs):
                before=len(ls); confirmed_pivots(bs,i,hs,ls)
                if len(ls)>before and i>=30:
                    a=atr30(bs,i); tol=max(b[4]*.001,a*.35)
                    candidate=fit_line(bs,ls,i,"low",2,tol)
                    if candidate is not None:
                        # Candidate must actually touch the newly confirmed low.
                        if abs(ls[-1][2]-line_at(candidate,ls[-1][1]))<=tol:
                            upd[b[0]+STEP]=(candidate,max(b[4]*.0005,a*.10),ls[-1][1])
            updates[sym]=upd
    elif mode in ("pivot1","pivot2"):
        right = 1 if mode == "pivot1" else 2
        updates = {sym:confirmed_low_updates(bs,right) for sym,bs in bars30.items()}
    elif mode in ('struct1','struct2'):
        right=1 if mode=='struct1' else 2
        updates={sym:structural_updates(bs,right) for sym,bs in bars30.items()}
    confirmed=n in (152,153,154)
    staged=n==154
    separation=2.0 if n==153 else 1.0
    v11=confirmed
    v9=mode.startswith("v9_")
    flag_mode=mode.startswith("v9_flag")
    trigger=float(mode.removeprefix("v9_flag")) if flag_mode else 5.
    lock_target=trigger
    lock_enabled=n not in (151,152,153,154)
    if v9:
        updates={sym:({} if v11 else structural_updates(bs,2)) for sym,bs in bars30.items()}
        close_ix={sym:{b[0]+STEP:i for i,b in enumerate(bs)} for sym,bs in bars30.items()}
        pivot_events={sym:{bs[i][0]+STEP:p for i in range(len(bs)) if (p:=pivot_at(bs,i,STEP,"low")) is not None} for sym,bs in bars30.items()}
        # Maintain only the recent confirmed low history; no future access.
        known_lows={sym:[] for sym in symbols}
    redraw_counts = []
    def finish(sym,raw,t,reason):
        p=positions.pop(sym); px=raw*(1-COST); qty=stake/p["entry"]
        gross=qty*(px-p["entry"]); fees=FEE*(stake+qty*px)
        hi=max(p["high"],px); lo=min(p["low"],px)
        redraw_counts.append(len(p["segments"])-1)
        trades.append(dict(time=stamp(t),symbol=sym,setup="TRENDLINE",
           entry_time=stamp(p["time"]),exit_time=stamp(t),entry=p["entry"],exit=px,
           stake=stake,initial_stop=p["initial"],final_stop=p["stop"],
           highest=hi,lowest=lo,mfe_pct=100*(hi/p["entry"]-1),
           mae_pct=100*(lo/p["entry"]-1),duration_min=(t-p["time"])/60,
           gross_pnl=gross,fees=fees,net_pnl=gross-fees,reason=reason,
           trail_active=p.get("locked",False),variant=name,period=label,
           entry_kind=p["formation"]["entry_kind"] if p.get("formation") and "entry_kind" in p["formation"] else "legacy_retest",
           risk_usdt=qty*(p["entry"]-p["initial"]),net_r=(gross-fees)/(qty*(p["entry"]-p["initial"])),
           redraws=len(p["segments"])-1,flag_holds=p.get("flag_holds",0),profit_locked=p.get("locked",False),
           net_mfe_pct=net_mark(p["entry"],hi/(1-HALF_SPREAD)),
           profit_lock_time=stamp(p["lock_time"]) if p.get("lock_time") is not None else "",
           profit_lock_stop=p.get("lock_stop")))
        if n>=151:
            trades[-1].update(warning_lines=len(p.get("warning_history",[])),warning_promotions=p.get("warning_promotions",0),accel10_reached=p.get("accel_armed",False))
        if chart_items is not None:
            chart_items.append(dict(row=trades[-1],opened=p["time"],closed=t,
                resistance=p["res"],original=p["original"],segments=p["segments"],
                stop_path=p["stop_path"]+[(t,p["stop"])],buffer=p["original_buffer"],
                formation=p.get("formation"),lock_time=p.get("lock_time"),lock_stop=p.get("lock_stop"),
                warning_history=p.get("warning_history",[])))
        cooldown[sym]=t+1800
    for t in range(start,end,60):
        # Exits triggered by the last closed 30m candle fill at next available open.
        for sym,p in list(positions.items()):
            bar=data[sym].get(t)
            if p["pending"] and bar is not None:
                finish(sym,bar[1],t,p.get("pending_reason","SAFETY_CLOSE"))
        for sym in symbols:
            sig=signals[sym][n].get(t)
            if sig is None: continue
            bar=data[sym].get(t)
            meta=sig[4] if len(sig)>4 else None
            def reject_fill(reason):
                if rejections is not None and n>=101:
                    rejections.append(dict(time=stamp(t),symbol=sym,model=name,stage="execution",reason=reason,
                        breakout_time=stamp(meta["breakout"][0]+meta.get("signal_step",STEP)),period=label))
            if sym in positions: reject_fill("position_already_open"); continue
            if len(positions)>=maxpos: reject_fill("max_positions"); continue
            if t<cooldown.get(sym,0): reject_fill("cooldown"); continue
            if bar is None: reject_fill("missing_execution_candle"); continue
            c,line,buffer,res=sig[:4]
            prices=entry_prices(n,sig,bar,t)
            if prices is None: reject_fill("entry_gap_or_risk_or_stop"); continue
            entry,stop=prices
            positions[sym]=dict(entry=entry,time=t,line=line,buffer=buffer,
                initial=stop,stop=stop,high=entry,low=entry,pending=False,
                res=res,original=line,original_buffer=buffer,segments=[(t,line,buffer)],
                stop_path=[(t,stop)],last_anchor=meta["low_points"][-1][0] if meta else line[0],
                formation=meta,locked=False,flag_since=None,flag_holds=0,
                floor=stop,warning_history=[],warning_promotions=0,accel_armed=False,anchor_price=(meta["low_points"][-1][1] if meta else stop))
        if v9:
            for sym in symbols:
                pivot=pivot_events[sym].get(t)
                if pivot:
                    known_lows[sym].append(pivot)
                    known_lows[sym]=known_lows[sym][-30:]
        for sym,p in list(positions.items()):
            bar=data[sym].get(t)
            if bar is None: continue
            _,o,h,l,c,_=bar
            if v9:
                # The actual stop is monotone. Below the profit lock the line
                # is a discretionary close trigger, not automatically a hard stop.
                bid_o=o*(1-HALF_SPREAD); bid_l=l*(1-HALF_SPREAD)
                direct=mode=="v9_direct" or p["locked"]
                old_level=line_at(p["line"],t)-p["buffer"]
                if direct:
                    p["stop"]=max(p["stop"],old_level)
                # A warning is never a hard stop before +10% is observed.
                if staged and bid_o>p["stop"]:
                    v15_manage_warning(p,t,bid_o,o)
                if confirmed and bid_o>p["stop"] and t in close_ix[sym]:
                    candidate=v15_contact_redraw(bars30[sym],close_ix[sym][t],p,known_lows[sym],separation)
                    if candidate:
                        line,buf,pt=candidate
                        level=line_at(line,t)-buf
                        if p["stop"]<level<bid_o:
                            if staged and len(p["segments"])>1 and not p["accel_armed"]:
                                # First white remains the hard stop. Keep one
                                # newer, intact acceleration line as a warning.
                                # Do not silently replace it while it holds.
                                if p.get("warning") is None:
                                    p["warning"]=candidate
                                    p["warning_history"].append([t,line,pt,None,"active"])
                            else:
                                if p.get("warning") is not None: v15_warning_end(p,t,"superseded")
                                v15_activate(p,candidate,t)
                if not v11 and bid_o>p["stop"] and t in updates[sym]:
                    choices=[]
                    for line,buf,pt in updates[sym][t]:
                        level=line_at(line,t)-buf
                        if (line[0]==p["last_anchor"] and pt>p["last_anchor"] and pt>=p["time"]
                            and (line[2]>p["line"][2] or (p["flag_since"] is not None and not direct))
                            and p["stop"]<level<bid_o):
                            choices.append((line,buf,pt,level))
                    if choices:
                        line,buf,pt,level=max(choices,key=lambda z:z[3])
                        p["line"],p["buffer"],p["last_anchor"]=line,buf,pt
                        p["anchor_price"]=line_at(line,pt)
                        p["segments"].append((t,line,buf))
                        if direct: p["stop"]=max(p["stop"],level)
                        elif n>=101:
                            p["stop"]=max(p["stop"],p["anchor_price"]-buf)
                record_stop(p,t)
                if min(bid_l,bid_o)<=p["stop"]:
                    fill=min(bid_o,p["stop"])
                    p["low"]=min(p["low"],fill)
                    reason=("PROFIT_LOCK_GAP" if bid_o<p["lock_stop"] else "PROFIT_LOCK_STOP") if p["locked"] and (n==91 or p["stop"]<=p["lock_stop"]+line_eps(p["lock_stop"])) else "SAFETY_STOP" if direct else "HARD_STOP"
                    finish(sym,fill/(1-HALF_SPREAD),t+60,reason); continue
                p["high"]=max(p["high"],h*(1-HALF_SPREAD)); p["low"]=min(p["low"],bid_l)
                if staged:
                    # Do not promote intra-minute: low/high order is unknown.
                    # If the warning is crossed, discard it without lowering
                    # the original hard stop, even if +10% hits in that minute.
                    w=p.get("warning")
                    if w is not None and l<line_at(w[0],t)-line_eps(l):
                        v15_warning_end(p,t+60,"broken")
                    if net_mark(p["entry"],h)>=ACCEL_NET_PCT:
                        p["accel_armed"]=True
                # OHLC intraminute order is unknown: existing stop is checked
                # first; a new floor can trigger in the same candle only
                # when the close proves it fell back after reaching the high.
                if lock_enabled and not p["locked"] and net_mark(p["entry"],h)>=trigger:
                    p["locked"]=True; p["flag_since"]=None
                    p["lock_time"]=t+60
                    p["lock_stop"]=net_lock_bid(p["entry"],lock_target)
                    p["stop"]=max(p["stop"],p["lock_stop"])
                    record_stop(p,t+60)
                    # High is known to precede the close. If the close has
                    # already crossed the new floor, model a stop fill at
                    # that floor. Otherwise apply it from the next minute;
                    # no assumption about whether the candle low preceded high.
                    if c*(1-HALF_SPREAD)<=p["stop"]:
                        finish(sym,p["stop"]/(1-HALF_SPREAD),t+60,"PROFIT_LOCK_STOP")
                    continue
                if not direct and t+60 in close_ix[sym]:
                    ix=close_ix[sym][t+60]
                    level=line_at(p["line"],t+60)-p["buffer"]
                    if c*(1-HALF_SPREAD)>level:
                        p["flag_since"]=None
                    else:
                        flag_start=bars30[sym][max(0,ix-4)][0]
                        prior=[q for q in known_lows[sym] if q[1]<flag_start and q[1]>=p["time"]]
                        previous=prior[-1][2] if prior else p["anchor_price"]
                        raised=max(p["stop"],previous-p["buffer"])
                        if (flag_mode and raised<c*(1-HALF_SPREAD) and flag_ok(bars30[sym],ix,p["time"],raised)
                            and (p["flag_since"] is None or t+60-p["flag_since"]<=5*STEP)):
                            if p["flag_since"] is None:
                                p["flag_holds"]+=1; p["flag_since"]=t+60
                            p["stop"]=raised
                            p["stop_path"].append((t+60,p["stop"]))
                        else:
                            p["pending"]=True; p["pending_reason"]="FLAG_FAILED" if p["flag_since"] is not None else "SAFETY_CLOSE"
                continue
            # Evaluate new lines only at the close which confirms a new pivot.
            # Never loosen the stop and never re-anchor based on future data.
            prev_stop=max(p["stop"],line_at(p["line"],t)-p["buffer"])
            if mode=="dynamic" and t in updates[sym]:
                line,buffer,pivot_time=updates[sym][t]
                candidate=line_at(line,t)-buffer
                if (pivot_time>p["time"] and line[2]>p["line"][2]
                    and prev_stop<candidate<o*(1-HALF_SPREAD)):
                    p["line"]=line; p["buffer"]=buffer
                    p["segments"].append((t,line,buffer))
            if mode in ("pivot1","pivot2") and t in updates[sym]:
                line,buffer,pivot_time=updates[sym][t]
                candidate=line_at(line,t)-buffer
                # New anchor is a real higher low after entry; do not jump
                # back to older anchors. A gap through the new stop
                # still triggers an exit at the available open.
                if (pivot_time > p["time"] and line[0]>=p["last_anchor"]
                    and prev_stop<candidate):
                    p["line"]=line; p["buffer"]=buffer
                    p["last_anchor"]=pivot_time
                    p["stop_path"].append((t,prev_stop))
                    p["segments"].append((t,line,buffer))
            if mode in ("struct1","struct2") and t in updates[sym] and o*(1-HALF_SPREAD)>prev_stop:
                choices=[]
                for line,buffer,pivot_time in updates[sym][t]:
                    candidate=line_at(line,t)-buffer
                    if (pivot_time>=p["time"] and pivot_time>p["last_anchor"]
                        and line[0]>=p["line"][0] and line[2]>p["line"][2]
                        and candidate>prev_stop):
                        choices.append((line,buffer,pivot_time,candidate))
                if choices:
                    line,buffer,pivot_time,candidate=max(choices,key=lambda z:(z[0][0],z[3]))
                    p["line"]=line; p["buffer"]=buffer; p["last_anchor"]=pivot_time
                    p["stop_path"].append((t,prev_stop))
                    p["segments"].append((t,line,buffer))
            p["stop"]=max(prev_stop,line_at(p["line"],t)-p["buffer"])
            record_stop(p,t)
            if mode in ("stop","dynamic","pivot1","pivot2","struct1","struct2") and l*(1-HALF_SPREAD)<=p["stop"]:
                fill=min(o*(1-HALF_SPREAD),p["stop"])
                p["low"]=min(p["low"],fill)
                finish(sym,fill/(1-HALF_SPREAD),t+60,"SAFETY_STOP")
                continue
            p["high"]=max(p["high"],h*(1-HALF_SPREAD))
            p["low"]=min(p["low"],l*(1-HALF_SPREAD))
            if mode=="close" and t+60 in complete[sym]:
                closing_stop=max(p["stop"],line_at(p["line"],t+60)-p["buffer"])
                if c*(1-HALF_SPREAD)<=closing_stop:
                    p["stop"]=closing_stop; p["pending"]=True
    for sym,p in list(positions.items()):
        t=end-60
        while t>=p["time"] and t not in data[sym]: t-=60
        finish(sym,data[sym][t][4],t+60,"END_OF_TEST")
    trades.sort(key=lambda r:r["exit_time"])
    ntr=len(trades); wins=[r["net_pnl"] for r in trades if r["net_pnl"]>0]
    loss=-sum(r["net_pnl"] for r in trades if r["net_pnl"]<0)
    net=sum(r["net_pnl"] for r in trades); equity=peak=dd=0.
    for r in trades:
        equity+=r["net_pnl"]; peak=max(peak,equity); dd=max(dd,peak-equity)
    return dict(variant=name,period=label,trades=ntr,wins=len(wins),
        winrate=round(100*len(wins)/max(1,ntr),2),net_usdt=round(net,4),
        fees=round(sum(r["fees"] for r in trades),4),
        profit_factor=round(sum(wins)/loss,3) if loss else None,
        max_realized_drawdown=round(dd,4),
        redraws=sum(redraw_counts),trades_with_redraw=sum(x>0 for x in redraw_counts),
        avg_net_r=round(sum(r["net_r"] for r in trades)/ntr,4) if ntr else None,
        total_net_r=round(sum(r["net_r"] for r in trades),4),flag_holds=sum(r["flag_holds"] for r in trades),profit_locked=sum(r["profit_locked"] for r in trades)),trades

def post_exit_review(rows, row):
    t=int(datetime.fromisoformat(row["exit_time"]).timestamp())
    points=[b for k in range(t,t+86400,60) if (b:=rows.get(k)) is not None]
    return dict(post_exit_24h_minutes=len(points),
        post_exit_24h_max_net_pct=round(net_mark(row["entry"],max(b[2] for b in points)),4) if points else "",
        post_exit_24h_min_net_pct=round(net_mark(row["entry"],min(b[3] for b in points)),4) if points else "")

def render_charts(data, items, job=None):
    """One chart per simulated trade, with the original entry and active stop history."""
    import zipfile
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.patches import Rectangle
    CHART_DIR.mkdir(exist_ok=True)
    index=[]
    for i,item in enumerate(items,1):
        row=item["row"]; sym=row["symbol"]
        opened,closed=item["opened"],item["closed"]
        res,safety=item["resistance"],item["original"]
        name=f'{job["job_id"]+"_" if job else ""}{i:04d}_{sym}_{row["variant"]}.png'
        meta=item.get("formation")
        def index_entry():
            return dict(id=i,file=name,symbol=sym,variant=row["variant"],net=row["net_pnl"],
                period=row["period"],net_r=row["net_r"],entry_time=row["entry_time"],
                exit_time=row["exit_time"],reanchors=len(item["segments"])-1,formation=meta,
                net_mfe_pct=row["net_mfe_pct"],profit_lock_time=row["profit_lock_time"],**post_exit_review(data[sym],row))
        if job and (CHART_DIR/name).is_file():
            index.append(index_entry())
            if i==1 or i%25==0: atomic_json(CHART_INDEX,index)
            continue
        if job and (i==1 or i%25==0):
            job_progress(job,phase=f"charts {i}/{len(items)}")
        first=data[sym].first if isinstance(data[sym],DiskCandles) else min(data[sym])
        start=max(first,opened-14*86400,min(res[0],safety[0],opened-24*STEP)-2*STEP)
        # Observational window only; no simulated stop or position beyond exit.
        last=data[sym].last if isinstance(data[sym],DiskCandles) else max(data[sym])
        shown_end=min(closed+86400,last+60)
        shown_end=max(closed,shown_end)
        minute={t:b for t in range((start+59)//60*60,shown_end,60) if (b:=data[sym].get(t)) is not None}
        chart_step=(meta or {}).get("entry_step",STEP)
        bars=aggregate(minute,chart_step//60) if minute else []
        partial=[b for t,b in sorted(minute.items()) if t>=shown_end//chart_step*chart_step]
        if partial:
            bars.append((shown_end//chart_step*chart_step,partial[0][1],max(b[2] for b in partial),
                         min(b[3] for b in partial),partial[-1][4],sum(b[5] for b in partial)))
        if not bars: raise RuntimeError(f'No chart candles for {sym} at {opened}')
        def x(t): return mdates.date2num(datetime.fromtimestamp(t,timezone.utc))
        fig,ax=plt.subplots(figsize=(12,6),dpi=125)
        fig.patch.set_facecolor('#111827'); ax.set_facecolor('#111827')
        width=chart_step/86400*.72
        for t,o,h,l,c,v in bars:
            color='#34d399' if c>=o else '#fb7185'
            ax.vlines(x(t),l,h,color=color,linewidth=.8)
            ax.add_patch(Rectangle((x(t)-width/2,min(o,c)),width,max(abs(c-o),(h-l)*.015,1e-12),color=color))
        def draw(line,a,b,color,label,style='-'):
            if b<=a: return
            ax.plot([x(a),x(b)],[line_at(line,a),line_at(line,b)],style,color=color,lw=1.6,label=label)
        draw(res,max(start,res[0]),opened,'#ef4444','Fallande motstånd')
        draw(safety,max(start,safety[0]),opened,'#facc15','Säkerhetslinje vid entry')
        meta=item.get("formation")
        if meta:
            for parent in meta.get("resistance_chain",[])[:-1]:
                ln=parent["line"]
                draw(ln,max(start,ln[0]),closed,"#64748b","Överliggande "+parent["tf"],"--")
            for label,pts,color in (
                ("Motståndspunkter",meta["res_points"],"#f87171"),
                ("Säkerhetsbottnar",meta["low_points"],"#fde047")):
                pts=[(t,y) for t,y in pts if start<=t<=closed]
                ax.scatter([x(t) for t,y in pts],[y for t,y in pts],
                           s=55,facecolors='none',edgecolors=color,linewidths=1.6,zorder=7,label=label)
                for k,(t,y) in enumerate(pts,1):
                    ax.annotate(("M" if label=="Motståndspunkter" else "S")+str(k),
                                (x(t),y),xytext=(0,8 if label=="Motståndspunkter" else -14),
                                textcoords="offset points",ha="center",color=color,fontsize=8)
            bt,bc=meta["breakout"]
            ax.scatter(x(bt),bc,marker='*',s=135,c='#fde047',zorder=8,label=f'Utbrott ({meta.get("signal_tf","30min")} stängning)')
            ax.scatter([x(t) for t,y in meta["retests"]],[y for t,y in meta["retests"]],
                       marker='o',s=55,facecolors='none',edgecolors='#f9a8d4',
                       linewidths=1.6,zorder=8,label='Återtest')
        segments=item['segments']
        for j,(at,line,buf) in enumerate(segments):
            end=segments[j+1][0] if j+1<len(segments) else closed
            colors=['#facc15','#fbbf24','#eab308','#fde047','#f59e0b']
            color=colors[min(j,len(colors)-1)]
            draw(line,at,end,color,'Aktiv ursprungslinje' if j==0 else f'Ny säkerhetslinje {j}')
            if j:
                # Dotted historical construction; only the solid portion
                # starting at the diamond was actually active in the test.
                draw(line,max(start,line[0]),at,color,None,'--')
                ax.scatter(x(at),line_at(line,at),marker='D',s=30,c=color,zorder=6)
        for k,(at,line,pt,until,why) in enumerate(item.get("warning_history",[])):
            end=min(closed,until if until is not None else closed)
            draw(line,max(start,line[0]),at,'#c4b5fd',None,'--')
            draw(line,at,end,'#c4b5fd','Bevakningslinje (ej stopp)' if k==0 else None,':')
        stops=item['stop_path']
        ax.step([x(t) for t,y in stops],[y for t,y in stops],where='post',
                color='#38bdf8',ls='--',lw=1.5,label='Faktisk stopp (bid)')
        if item.get("lock_time") is not None:
            at=item["lock_time"]; floor=item["lock_stop"]
            pct=net_mark(row["entry"],floor/(1-HALF_SPREAD))
            ax.scatter(x(at),floor,c='#22c55e',marker='D',s=75,zorder=9,label=f'+{pct:.2f} % netto: stopp aktiverad')
            ax.hlines(floor,x(at),x(closed),color='#22c55e',linestyles=':',lw=1.5)
        ax.scatter(x(opened),row['entry'],c='#34d399',marker='^',s=105,zorder=8,label='Entry')
        ax.scatter(x(closed),row['exit'],c='#fb7185',marker='v',s=105,zorder=8,label='Exit')
        ax.axvline(x(opened),color='#34d399',alpha=.3); ax.axvline(x(closed),color='#fb7185',alpha=.3)
        if shown_end>closed:
            ax.axvspan(x(closed),x(shown_end),color="#64748b",alpha=.20,label="Efter exit – endast observation")
        ax.set_xlim(x(start)-width,x(shown_end)+width*2)
        low=min(min(b[3] for b in bars),row["entry"],row["exit"],min(y for t,y in stops)); high=max(max(b[2] for b in bars),row["entry"],row["exit"],max(y for t,y in stops)); pad=max((high-low)*.12,high*.003)
        ax.set_ylim(low-pad,high+pad)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m %H:%M',tz=timezone.utc)); fig.autofmt_xdate()
        ax.tick_params(colors='#cbd5e1'); ax.grid(alpha=.12); ax.set_ylabel('Pris (USDT)',color='#cbd5e1')
        for spine in ax.spines.values(): spine.set_color('#334155')
        ax.legend(loc='best',fontsize=8,facecolor='#1e293b',labelcolor='white')
        slope_label=(f" | S-lutning {meta['support_slope_pct_day']:.2f}%/dygn" if meta and "support_slope_pct_day" in meta else "")
        post=post_exit_review(data[sym],row)
        post_label=(f" | Efter exit: {post['post_exit_24h_minutes']/60:.1f}h | max netto {post['post_exit_24h_max_net_pct']:+.2f}%" if post["post_exit_24h_minutes"] else " | Ingen data efter exit")
        ax.set_title(f"{sym} • {row['variant']} • {row['net_pnl']:+.3f} USDT\n{chart_step//60}m, UTC | {row['period']} | {row['entry_kind']} | {row['net_r']:+.2f}R | MFE netto {row['net_mfe_pct']:+.2f}% | {row['reason']}{slope_label}\n{post_label}",color='white')
        tmp_image=(CHART_DIR/name).with_suffix('.tmp')
        try:
            fig.savefig(tmp_image,format='png',bbox_inches='tight',facecolor=fig.get_facecolor())
            tmp_image.replace(CHART_DIR/name)
        finally: plt.close(fig)
        index.append(index_entry())
        if job and (i==1 or i%25==0):
            atomic_json(CHART_INDEX,index)
    tmp=CHART_ZIP.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('index.json',json.dumps(index,ensure_ascii=False))
        for item in index: z.write(CHART_DIR/item['file'],item['file'])
    tmp.replace(CHART_ZIP)
    atomic_json(CHART_INDEX,index)
    print(f"CHARTS {len(index)}",flush=True)


def run_backtest(days,stake,symbols,maxpos,make_charts=True,job=None):
    if not 10<=days<=120 or not 1<=maxpos<=20 or not math.isfinite(stake) or stake<=0:
        raise ValueError("Invalid backtest settings")
    symbols=list(dict.fromkeys(symbols))
    if not symbols: raise ValueError("No coins")
    if any(normalize_symbol(s)!=s for s in symbols): raise ValueError("Invalid symbols")
    end=job["end"] if job else int(time.time())//STEP*STEP; start=end-days*86400
    split=start+int(days*.67)*86400
    data={}; signals={}; diagnostics={}; forward=[]; rejected=[]
    for ix,sym in enumerate(symbols):
        if job: job_progress(job,phase="coin "+sym,completed_coins=ix)
        rows=disk_minutes(sym,start-WARMUP,end) if job else download(sym,start-WARMUP,end)
        data[sym]=rows
        bs=aggregate(rows,30)
        if isinstance(rows,DiskCandles): rows.bars30=bs
        cp=private_dir(CACHE_DIR/"signals")/(sym+".json.gz") if job else None
        if cp and cp.exists():
            saved=read_checkpoint(cp)
            signals[sym]={int(n):{int(t):sig for t,sig in ss.items()} for n,ss in saved["signals"].items()}
            diagnostics[sym]=saved["diagnostics"]
            forward.extend(saved["forward"]); rejected.extend(saved["rejected"])
            print("SIGNALS_REUSED",sym,flush=True)
            if job: job_progress(job,completed_coins=ix+1)
            continue
        fi,ri=len(forward),len(rejected)
        # Native larger candles provide 3 years of context without downloading
        # 3 years of one-minute candles. Minute prices are used for execution only.
        hist={kind:history_download(sym,kind,step,start-HISTORY_DAYS*86400,end) for kind,step in TF}
        # Use actual aggregated minute candles where available, keeping native earlier history.
        merged={b[0]:b for b in hist["30min"] if b[0]<(rows.first if isinstance(rows,DiskCandles) else min(rows))}
        merged.update({b[0]:b for b in bs})
        hist["30min"]=sorted(merged.values())
        merged={b[0]:b for b in hist["1hour"] if b[0]<(rows.first if isinstance(rows,DiskCandles) else min(rows))}
        merged.update({b[0]:b for b in aggregate(rows,60)})
        hist["1hour"]=sorted(merged.values())
        new,nd=v9_signals(hist)
        signals[sym]={n:new["break"] for _,n,_ in VARIANTS}
        diagnostics[sym]={"v9":nd,"history_bars":{k:len(v) for k,v in hist.items()}}
        print(sym,diagnostics[sym],flush=True)
        for n,ss in signals[sym].items():
            if n!=91: continue
            for t,sig in ss.items():
                c,line,buffer,res=sig[:4]
                meta=sig[4] if len(sig)>4 else None
                if not start<=t<end or t not in rows: continue
                # Research only: future returns are never used to enter or select a signal.
                prices=entry_prices(n,sig,rows[t],t)
                if prices is None: continue
                entry,stop=prices
                row=dict(symbol=sym,time=stamp(t),
                         period="train" if t<split else "validation",entry=entry,
                         stop=stop,entry_model={81:"v8_breakout",82:"v8_retest",83:"v8_hybrid",84:"v8_2touch_hybrid",91:"v9_breakout",92:"v9_retest"}.get(n,V12_NAMES.get(n,V10_NAMES.get(n,"v5_near" if n==4 else "v4"))),
                         touches=meta["required"] if n>=81 else 2 if n==4 else n,
                         entry_kind=meta["entry_kind"] if n>=81 else "legacy_retest",
                         breakout_time=stamp(meta["breakout"][0]+meta.get("signal_step",STEP)) if meta else "",
                         safety_anchors=";".join(stamp(t) for t,y in meta["low_points"]) if meta else "",
                         resistance_chain=json.dumps(meta.get("resistance_chain",[])) if meta else "[]",
                         support_chain=json.dumps(meta.get("support_chain",[])) if meta else "[]",
                         support_source=meta.get("support_source","local_30m") if meta else "legacy")
                boundary=split if t<split else end
                for m in (15,30,60,120):
                    b=rows.get(t+(m-1)*60) if t+m*60<=boundary else None
                    row[f"net_{m}m_pct"]=(100*((b[4]*(1-COST)/entry)*(1-FEE)-1-FEE)
                                         if b else "")
                forward.append(row)
        if cp:
            checkpoint(cp,dict(signals=signals[sym],diagnostics=diagnostics[sym],forward=forward[fi:],rejected=rejected[ri:]))
        if job: job_progress(job,completed_coins=ix+1)
        del hist,merged,new
    train=[]; validation=[]; selected_rows=[]; chart_items=[]; train_examples={}
    def model_result(v,label,a,b):
        cp=private_dir(CACHE_DIR/"models")/(v[0]+"_"+label+".json.gz") if job else None
        if cp and cp.exists():
            saved=read_checkpoint(cp)
            rejected.extend(saved["rejected"])
            print("MODEL_REUSED",v[0],label,flush=True)
            return saved["summary"],saved["trades"],saved["charts"]
        examples=[]; ri=len(rejected)
        summary,trades=simulate(data,signals,v,label,a,b,stake,maxpos,examples if make_charts else None,rejected)
        if cp: checkpoint(cp,dict(summary=summary,trades=trades,charts=examples,rejected=rejected[ri:]))
        return summary,trades,examples
    for ix,v in enumerate(VARIANTS):
        if job: job_progress(job,phase="train "+v[0],completed_models=ix)
        summary,_,examples=model_result(v,"train",start,split)
        train_examples[v[0]]=examples
        train.append(summary); print("TRAIN",summary,flush=True)
    eligible=[s for s in train if s["trades"]>=20 and s["net_usdt"]>0]
    chosen=max(eligible,key=lambda s:s["net_usdt"]) if eligible else None
    selected=chosen["variant"] if chosen else None
    for ix,v in enumerate(VARIANTS):
        if job: job_progress(job,phase="validation "+v[0],completed_models=len(VARIANTS)+ix)
        summary,rs,examples=model_result(v,"validation",split,end)
        validation.append(summary); print("VALIDATION",summary,flush=True)
        selected_rows.extend(rs); chart_items.extend(examples)
    if job: job_progress(job,phase="export",completed_models=2*len(VARIANTS))
    atomic_csv(REJECTIONS,rejected,"time symbol model stage reason breakout_time period".split())
    for row in selected_rows:
        row.update(post_exit_review(data[row["symbol"]],row))
    atomic_csv(TRADES,selected_rows,FIELDS+["warning_lines","warning_promotions","accel10_reached","post_exit_24h_minutes","post_exit_24h_max_net_pct","post_exit_24h_min_net_pct"])
    atomic_csv(SUMMARY,train+validation,list(train[0]))
    atomic_csv(SIGNAL_CSV,forward,
        "symbol time touches period entry stop entry_model net_15m_pct net_30m_pct net_60m_pct net_120m_pct breakout_time safety_anchors entry_kind resistance_chain support_chain support_source".split())
    for v in validation:
        chart_items.extend(train_examples[v["variant"]])
    result=dict(version="V15",job_id=job["job_id"] if job else None,days=days,stake=stake,maxpos=maxpos,coins=len(symbols),
        history_days_requested=HISTORY_DAYS,exchange="KuCoin",research_only=True,
        entry_paths={"V9":[tf for tf,_ in TF]},
        exit_tf="30min",retest_window_hours=24,profit_lock_net_pct=5,profit_lock_trigger_net_pct=5,
        v15=dict(entry="identical_v9_breakout_signals",exit_variants={"v9_break_direct":"baseline_lock5","v15_v9_no_lock":"original_v9_redraw_no_lock","v15_contact_1atr":"last_parent_contact_1atr_no_lock","v15_contact_2atr":"last_parent_contact_2atr_no_lock","v15_contact_1atr_accel10":"last_parent_contact_1atr_warning_until_10pct"},confirmation="30m close above preceding swing high; min 4 bars between anchors; pivot confirmed two bars later; candidate never crosses wick; activation next minute",contact_atr=CONTACT_ATR,accel_net_pct=ACCEL_NET_PCT,post_exit_hours=24),
        costs=dict(fee_per_side=FEE,slippage_per_side=SLIP,half_spread_per_side=HALF_SPREAD),
        validation_note="This split may overlap previous experiments; not a fresh holdout.",
        selected_train=selected or "Ingen lönsam modell med minst 20 träningstrades",
        qualified=chosen is not None,train_period=[stamp(start),stamp(split)],
        validation_period=[stamp(split),stamp(end)],validation_days=(end-split)//86400,
        diagnostics=diagnostics,comparison=[dict(variant=a["variant"],
        train_net=a["net_usdt"],val_net=b["net_usdt"],val_trades=b["trades"],
        val_winrate=b["winrate"],val_pf=b["profit_factor"],val_dd=b["max_realized_drawdown"],
        train_redraws=a["redraws"],val_redraws=b["redraws"],val_avg_r=b["avg_net_r"],val_flags=b["flag_holds"],val_locked=b["profit_locked"])
        for a,b in zip(train,validation)])
    durable_json(RESULT,result)
    print("RESULT_READY",json.dumps(result,ensure_ascii=False),flush=True)
    if make_charts:
        try:
            if job: job_progress(job,phase="charts")
            render_charts(data,chart_items,job)
        except Exception as exc:
            print("CHART_ERROR",repr(exc),flush=True)
            raise
    for rows in data.values():
        if isinstance(rows,DiskCandles): rows.close()
    print("DONE",flush=True)


# ============= MOCK TRADING AND TELEGRAM =============
"""Momentum LONG — MOCK only, with integrated strategy comparison."""
import os, sys, csv, json, time, math, asyncio, logging, subprocess, re
from pathlib import Path
from datetime import datetime, timezone
from urllib.request import urlopen
from urllib.parse import urlencode

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("momentum_mock")

ROOT = Path(__file__).resolve().parent
STATE = Path("momentum_mock_state.json")
MOCK = Path("momentum_mock_trades.csv")
BT_LOG = Path("momentum_backtest_v15.log")
BT_RESULT = Path("momentum_backtest_results_v15.json")
BT_TRADES = Path("momentum_backtest_trades_v15.csv")
BT_COMPARE = Path("momentum_backtest_comparison_v15.csv")
BT_SIGNALS = Path("momentum_backtest_signals_v15.csv")
BT_REJECTIONS = REJECTIONS
DEFAULT = [x+"-USDT" for x in "BTC ETH SOL XRP ADA DOGE LINK AVAX LTC DOT".split()]
FEE, SLIP = .001, .0002
HEADERS = ("time symbol setup entry_time exit_time entry exit stake initial_stop "
           "final_stop highest lowest mfe_pct mae_pct duration_min gross_pnl fees "
           "net_pnl reason trail_active trade_id").split()

def stamp(t=None):
    return datetime.fromtimestamp(time.time() if t is None else t,timezone.utc).isoformat()

def atomic_json(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def read_csv(path):
    if not path.exists(): return []
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def recover_result(allow_log=False):
    """Recover a complete V15 result when its JSON was never committed.
    Never combine different periods or report a partial variant set as complete.
    """
    if BT_RESULT.exists():
        try:
            obj=json.loads(BT_RESULT.read_text(encoding="utf-8"))
            job=load_job()
            if obj.get("version") in ("V15",) and len(obj.get("comparison",[]))==len(VARIANTS) and (not job or obj.get("job_id")==job["job_id"]):
                return obj
        except (OSError,ValueError): pass
    # While the worker is active, it alone commits the JSON. Avoid a concurrent
    # write to its temporary file. The result is available before chart rendering.
    if not allow_log or load_job() is not None: return None
    expected={(v[0],p) for v in VARIANTS for p in ("train","validation")}
    rows=read_csv(BT_COMPARE)
    def complete(rs):
        return len(rs)==len(expected) and {(r.get("variant"),r.get("period")) for r in rs}==expected
    from_log=False
    if not complete(rows):
        if not allow_log or not BT_LOG.exists(): return None
        import ast
        rows=[]
        for ln in BT_LOG.read_text(encoding="utf-8",errors="replace").splitlines():
            if ln.startswith(("TRAIN ","VALIDATION ")):
                try:
                    obj=ast.literal_eval(ln.split(" ",1)[1])
                    if isinstance(obj,dict): rows.append(obj)
                except (ValueError,SyntaxError): continue
        if not complete(rows): return None
        from_log=True
    try:
        by={(r["variant"],r["period"]):r for r in rows}
        def num(r,key,default=0):
            x=r.get(key,default)
            return float(x) if x not in ("",None) else None
        comp=[]
        for name,_,_ in VARIANTS:
            a,b=by[(name,"train")],by[(name,"validation")]
            comp.append(dict(variant=name,train_net=float(a["net_usdt"]),val_net=float(b["net_usdt"]),
                val_trades=int(b["trades"]),val_winrate=float(b["winrate"]),val_pf=num(b,"profit_factor",None),
                val_dd=float(b["max_realized_drawdown"]),train_redraws=int(a["redraws"]),
                val_redraws=int(b["redraws"]),val_avg_r=num(b,"avg_net_r",None),
                val_flags=int(b.get("flag_holds",0)),val_locked=int(b.get("profit_locked",0))))
        elig=[r for r in rows if r["period"]=="train" and int(r["trades"])>=20 and float(r["net_usdt"])>0]
        selected=max(elig,key=lambda r:float(r["net_usdt"]))["variant"] if elig else "Ingen lönsam modell med minst 20 träningstrades"
        obj=dict(version="V15",recovered=True,recovery_source="log" if from_log else "comparison_csv",
                 selected_train=selected,qualified=bool(elig),validation_days="okänt",comparison=comp)
        if from_log:
            atomic_csv(BT_COMPARE,rows,list(rows[0]))
        atomic_json(BT_RESULT,obj)
        return obj
    except (KeyError,ValueError,TypeError,OSError) as exc:
        log.warning("Backtest recovery failed: %s",exc)
        return None


def ensure_log():
    if not MOCK.exists() or not MOCK.stat().st_size:
        with MOCK.open("w",newline="",encoding="utf-8") as f:
            csv.writer(f).writerow(HEADERS)
        return
    with MOCK.open(newline="",encoding="utf-8-sig") as f:
        old=next(csv.reader(f),[])
    if old[:len(HEADERS)]==HEADERS: return
    if not {"symbol","net_pnl"}.issubset(old):
        raise RuntimeError("Unknown mock CSV schema; preserve old log before upgrading")
    rows=read_csv(MOCK)
    fields=HEADERS+[h for h in old if h not in HEADERS]
    backup=MOCK.with_name(MOCK.stem+".before_upgrade_"+str(time.time_ns())+".csv")
    backup.write_bytes(MOCK.read_bytes())
    tmp=MOCK.with_suffix(".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(MOCK)

def append_trade(row):
    with MOCK.open(newline="",encoding="utf-8") as f:
        fields=next(csv.reader(f))
    with MOCK.open("a",newline="",encoding="utf-8") as f:
        csv.DictWriter(f,fieldnames=fields).writerow(row)

def ema(vals,n):
    if len(vals)<n: return None
    x=sum(vals[:n])/n
    for v in vals[n:]: x+=(v-x)*2/(n+1)
    return x

def public(endpoint,params):
    url="https://api.kucoin.com"+endpoint+"?"+urlencode(params)
    with urlopen(url,timeout=10) as r: d=json.load(r)
    if d.get("code")!="200000" or d.get("data") is None:
        raise RuntimeError("KuCoin: "+str(d.get("msg",d))[:150])
    return d["data"]

def candles(symbol,minutes):
    step=minutes*60; end=int(time.time())
    raw=public("/api/v1/market/candles",dict(symbol=symbol,type=f"{minutes}min",
               startAt=end-step*112,endAt=end))
    result={}
    for x in raw:
        t=int(x[0]); o,c,h,l,v=map(float,x[1:6])
        if t+step<=end and all(math.isfinite(z) for z in (o,c,h,l,v)) and 0<l<=min(o,c)<=max(o,c)<=h and v>=0:
            result[t]=(t,o,h,l,c,v)
    return sorted(result.values())[-100:]

def ticker(symbol):
    d=public("/api/v1/market/orderbook/level1",{"symbol":symbol})
    bid=float(d["bestBid"]); ask=float(d["bestAsk"])
    if not (math.isfinite(bid) and math.isfinite(ask) and 0<bid<=ask):
        raise RuntimeError("Invalid bid/ask")
    return bid,ask

def signal(one,five):
    if len(one)<60 or len(five)<60: return None,"WARMUP"
    t,o,h,l,c,v=one[-1]
    if t+60<time.time()-90 or five[-1][0]+300<time.time()-390:
        return None,"STALE"
    if t-one[-21][0]!=1200: return None,"GAP"
    close5=[x[4] for x in five]
    fast,slow=ema(close5,20),ema(close5,50)
    if fast<=slow or c<slow: return None,"TREND"
    e=ema([x[4] for x in one],20)
    a=sum(max(one[i][2]-one[i][3],abs(one[i][2]-one[i-1][4]),
              abs(one[i][3]-one[i-1][4])) for i in range(len(one)-14,len(one)))/14
    if not .0005<=a/c<=.008: return None,"ATR"
    avg=sum(x[5] for x in one[-21:-1])/20
    if avg<=0 or v<avg*.85: return None,"VOLUME"
    if c<=o or h-l>3*a: return None,"CANDLE"
    pull=min(x[3] for x in one[-5:-1])<=e+a*.4 and c>e and c>one[-2][2]
    breakout=c>max(x[2] for x in one[-9:-1]) and v>=avg*1.15
    if not (pull or breakout) or c-e>3*a: return None,"SETUP"
    risk=max(c*.0035,a*1.8)
    if risk>c*.012: return None,"RISK"
    return dict(time=t,close=c,atr=a,distance=risk,setup="PULLBACK" if pull else "BREAKOUT"),"SIGNAL"

def find_signal(symbol):
    return signal(candles(symbol,1),candles(symbol,5))

def normalize_symbol(s):
    s=s.upper().replace("/","-")
    if s.endswith("USDT") and "-" not in s: s=s[:-4]+"-USDT"
    if "-" not in s: s+="-USDT"
    if not re.fullmatch(r"[A-Z0-9]{1,15}-USDT",s): raise ValueError()
    return s

def metrics(rows):
    vals=[float(r["net_pnl"]) for r in rows if r.get("net_pnl") not in (None,"")]
    wins=sum(x>0 for x in vals)
    return dict(trades=len(vals),wins=wins,losses=len(vals)-wins,net=sum(vals))

class Engine:
    def __init__(self):
        self.on=False; self.coins=DEFAULT.copy(); self.stake=100.; self.maxpos=5
        self.positions={}; self.cooldown={}; self.last_signal={}; self.scan={}
        self.chat_id=None; self.stats=dict(trades=0,wins=0,losses=0,net=0.)
        self.load()
        configured=os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID")
        saved_owner=None
        if OWNER_FILE.exists():
            saved_owner=int(json.loads(OWNER_FILE.read_text(encoding="utf-8"))["chat_id"])
        if configured:
            self.chat_id=int(configured)
        elif saved_owner is not None:
            if self.chat_id is not None and self.chat_id!=saved_owner:
                raise RuntimeError("Conflicting saved Telegram owner: set TELEGRAM_CHAT_ID")
            self.chat_id=saved_owner
        ensure_log()
        # If a close was logged just before a crash, do not close it twice.
        closed={r.get("trade_id") for r in read_csv(MOCK) if r.get("trade_id")}
        for sym,p in list(self.positions.items()):
            if p["trade_id"] in closed: del self.positions[sym]
        self.save()

    def load(self):
        if not STATE.exists(): return
        d=json.loads(STATE.read_text(encoding="utf-8"))
        self.coins=list(dict.fromkeys(normalize_symbol(s) for s in d.get("coins",DEFAULT)))
        self.stake=float(d.get("stake",100)); self.maxpos=int(d.get("maxpos",5))
        self.chat_id=int(d["chat_id"]) if d.get("chat_id") else None
        self.cooldown=d.get("cooldown",{}); self.last_signal=d.get("last_signal",{})
        self.stats.update(d.get("stats",{}))
        if not self.coins or not math.isfinite(self.stake) or self.stake<=0 or not 1<=self.maxpos<=20:
            raise RuntimeError("Invalid saved settings")
        for sym,old in d.get("positions",{}).items():
            p=dict(old)
            p.setdefault("symbol",sym)
            p.setdefault("active",p.get("trail_active",False))
            p.setdefault("lowest",p["entry"])
            p.setdefault("highest",p["entry"])
            p.setdefault("qty",p["stake"]/p["entry"])
            p.setdefault("trade_id",f'{sym}-{p["opened"]}')
            for key in ("entry","stake","qty","initial_stop","stop","opened","atr"):
                if not math.isfinite(float(p[key])) or float(p[key])<=0:
                    raise RuntimeError("Invalid saved open position: "+sym)
            if p["initial_stop"]>=p["entry"]: raise RuntimeError("Invalid saved stop")
            self.positions[sym]=p
        # Always pause new entries on deploy, even when previous engine was ON.

    def save(self):
        if self.chat_id is not None:
            durable_json(OWNER_FILE,dict(chat_id=self.chat_id))
        durable_json(STATE,dict(engine_on=self.on,coins=self.coins,stake=self.stake,
             maxpos=self.maxpos,positions=self.positions,cooldown=self.cooldown,
             last_signal=self.last_signal,stats=self.stats,chat_id=self.chat_id))

    def status(self):
        s=self.stats; n=s["trades"]
        return (f'MP TRENDLINE MTF V15 | MOCK ONLY\nEngine: {"ON" if self.on else "OFF"}\n'
            f'Coins: {len(self.coins)} | Stake: {self.stake:.2f} USDT\n'
            f'Öppna: {len(self.positions)}/{self.maxpos}\n'
            f'V15: backtest-only | LONG | V9-entry | dynamisk säkerhetslinje\n'
            f'Trades: {n} | Wins: {s["wins"]}\n'
            f'Winrate: {100*s["wins"]/n if n else 0:.2f}%\n'
            f'Netto: {s["net"]:+.4f} USDT\n\n'+
            "\n".join(f"{k}: {v}" for k,v in self.scan.items()))

    def open(self,sym,s,bid,ask):
        if not self.on or sym not in self.coins or sym in self.positions or len(self.positions)>=self.maxpos:
            return None
        if time.time()<self.cooldown.get(sym,0) or (ask-bid)/ask>.0008:
            return None
        entry=ask*(1+SLIP)
        if abs(entry/s["close"]-1)>.0015: return None
        now=int(time.time()); stop=entry-s["distance"]
        p=dict(symbol=sym,setup=s["setup"],entry=entry,stake=self.stake,
               qty=self.stake/entry,initial_stop=stop,stop=stop,highest=entry,
               lowest=entry,active=False,opened=now,atr=s["atr"],trade_id=f"{sym}-{time.time_ns()}")
        self.positions[sym]=p; self.save()
        return (f'🟢 ENTRY {sym} | MOCK\n{s["setup"]}\nStake: {p["stake"]:.2f} USDT\n'
                f'Entry: {entry:.8g}\nSL: {stop:.8g}\n2R: {entry+2*(entry-stop):.8g}')

    def close(self,sym,bid,reason):
        p=self.positions[sym]; now=int(time.time()); px=bid*(1-SLIP)
        gross=p["qty"]*(px-p["entry"]); fees=FEE*(p["stake"]+p["qty"]*px)
        net=gross-fees; hi=max(p["highest"],px); lo=min(p["lowest"],px)
        row=dict(time=stamp(now),symbol=sym,setup=p.get("setup","UNKNOWN"),
            entry_time=stamp(p["opened"]),exit_time=stamp(now),entry=p["entry"],exit=px,
            stake=p["stake"],initial_stop=p["initial_stop"],final_stop=p["stop"],
            highest=hi,lowest=lo,mfe_pct=100*(hi/p["entry"]-1),
            mae_pct=100*(lo/p["entry"]-1),duration_min=(now-p["opened"])/60,
            gross_pnl=gross,fees=fees,net_pnl=net,reason=reason,
            trail_active=p["active"],trade_id=p["trade_id"])
        append_trade(row)
        self.stats["trades"]+=1; self.stats["wins" if net>0 else "losses"]+=1
        self.stats["net"]+=net
        del self.positions[sym]; self.cooldown[sym]=now+300; self.save()
        return (f'{"🟢" if net>0 else "🔴"} EXIT {sym} | MOCK\n{reason}\n'
                f'Entry: {p["entry"]:.8g}\nExit: {px:.8g}\n'
                f'Gross: {gross:+.4f}\nFees: {fees:.4f}\nNetto: {net:+.4f} USDT')

    def manage(self,sym,bid):
        p=self.positions[sym]
        p["highest"]=max(p["highest"],bid); p["lowest"]=min(p["lowest"],bid)
        if bid<=p["stop"]:
            reason="TRAIL_STOP" if p["active"] else "BREAK_EVEN" if p["stop"]>p["initial_stop"] else "STOP_LOSS"
            return self.close(sym,bid,reason)
        if time.time()-p["opened"]>=3600:
            return self.close(sym,bid,"TIME_EXIT")
        risk=p["entry"]-p["initial_stop"]
        be=p["entry"]*(1+FEE)/((1-FEE)*(1-SLIP))
        was=p["active"]
        if bid>=p["entry"]+max(risk,p["entry"]*.0045):
            p["stop"]=max(p["stop"],be+p["entry"]*.0003)
        if bid>=p["entry"]+2*risk: p["active"]=True
        if p["active"]:
            p["stop"]=max(p["stop"],be+p["entry"]*.0025,
                          p["highest"]-max(p["atr"]*1.5,p["entry"]*.0025))
        self.save()
        if p["active"] and not was:
            return f'🔔 {sym}: 2R nått. Trailing aktiv. SL {p["stop"]:.8g}'

def run():
    from telegram import ReplyKeyboardMarkup
    from telegram.ext import Application,CommandHandler
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError: pass
    token=os.getenv("TELEGRAM_TOKEN") or os.getenv("BOT_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN")
    if not token: raise RuntimeError("Missing TELEGRAM_TOKEN")
    e=Engine(); proc=None
    keys=ReplyKeyboardMarkup([
        ["/status","/pnl","/open"],["/engine_on","/engine_off"],
        ["/stake","/coins","/maxpos"],["/trades","/stats","/reset"],
        ["/backtest","/backtest_status","/backtest_result"],["/backtest_resume"],
        ["/export_trades","/export_backtest"],["/charts","/chart","/export_charts"]],resize_keyboard=True)
    async def reply(u,text):
        for i in range(0,len(text),3800):
            await u.effective_message.reply_text(text[i:i+3800],reply_markup=keys)
    async def notify(app,msg):
        if msg and e.chat_id:
            try: await app.bot.send_message(e.chat_id,msg)
            except Exception as ex: log.warning("Telegram send failed: %s",type(ex).__name__)
    async def scan_loop(app):
        last={}
        while True:
            if e.on:
                for sym in e.coins.copy():
                    if not e.on or len(e.positions)>=e.maxpos: break
                    if sym in e.positions or time.time()<e.cooldown.get(sym,0): continue
                    minute=int(time.time())//60
                    if last.get(sym)==minute: continue
                    last[sym]=minute
                    try:
                        s,reason=await asyncio.to_thread(find_signal,sym); e.scan[sym]=reason
                        if not s or e.last_signal.get(sym)==s["time"] or not e.on: continue
                        bid,ask=await asyncio.to_thread(ticker,sym)
                        if not e.on or time.time()-(s["time"]+60)>90: continue
                        e.last_signal[sym]=s["time"]; e.save()
                        await notify(app,e.open(sym,s,bid,ask))
                    except Exception as ex:
                        e.scan[sym]="ERROR "+type(ex).__name__
                        log.warning("Scan %s: %s",sym,ex)
            await asyncio.sleep(3)
    async def position_loop(app):
        while True:
            for sym,p in list(e.positions.items()):
                try:
                    bid,_=await asyncio.to_thread(ticker,sym)
                    if e.positions.get(sym) is p: await notify(app,e.manage(sym,bid))
                except Exception as ex: log.warning("Manage %s: %s",sym,ex)
            await asyncio.sleep(5)
    async def post_init(app):
        app.bot_data["tasks"]=[asyncio.create_task(position_loop(app))]
    async def post_stop(app):
        for t in app.bot_data.get("tasks",[]): t.cancel()
        await asyncio.gather(*app.bot_data.get("tasks",[]),return_exceptions=True)
        # Do not stop a backtest just because Telegram is restarting.
    def running(): return (proc is not None and proc.poll() is None) or worker_running()
    def launch(job):
        nonlocal proc
        with BT_LOG.open("a",encoding="utf-8") as out:
            proc=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"--backtest-job",job["job_id"]],
                stdout=out,stderr=subprocess.STDOUT,start_new_session=True,
                env=dict(os.environ,BOT_DATA_DIR=str(Path.cwd())))

    async def export(u,paths):
        for path in paths:
            if path==CHART_ZIP and not CHART_ZIP.exists():
                await reply(u,"Grafer ej färdiga eller inte begärda. /backtest 120 charts"); continue
            if path in (BT_TRADES,BT_COMPARE,BT_RESULT,BT_SIGNALS,BT_REJECTIONS):
                d=recover_result(allow_log=not running())
                if d is None:
                    await reply(u,"Inga kompletta backtestresultat ännu."); continue
                if d.get("recovery_source")=="log" and path in (BT_TRADES,BT_SIGNALS,BT_REJECTIONS):
                    await reply(u,f"{path.name}: kan inte verifiera att filen tillhör det återställda testet."); continue
            if not path.exists(): await reply(u,f"Saknar {path.name}"); continue
            with path.open("rb") as f:
                await u.effective_message.reply_document(document=f,filename=path.name)
    async def command(u,ctx):
        nonlocal proc
        cmd=u.effective_message.text.split()[0].split("@")[0].lower()[1:]
        args=ctx.args
        if u.effective_chat.type!="private": return
        if e.chat_id is None:
            if cmd != "start":
                return await reply(u,"Skriv /start för att registrera din privata chatt.")
            # Optional setup PIN; existing configured owner always takes precedence.
            pin = os.getenv("BOT_SETUP_PIN")
            if pin:
                import hmac
                if len(args) != 1 or not hmac.compare_digest(str(args[0]), pin):
                    return await reply(u,"Registrering kräver /start följt av din setup-PIN.")
            e.chat_id = u.effective_chat.id
            try:
                e.save()
            except Exception:
                e.chat_id = None
                log.exception("Could not save chat owner")
                return await reply(u,"Kunde inte spara Chat ID. Kontrollera serverns skrivbehörighet.")
            log.info("Telegram owner registered")
            return await reply(u,f"✅ Chat ID sparat: {e.chat_id}\n\n"+e.status())
        if u.effective_chat.id!=e.chat_id:
            await reply(u,"Åtkomst nekad. Kontakta botens ägare."); return
        try:
            if cmd in ("start","status","pnl"): await reply(u,e.status())
            elif cmd=="engine_on":
                if running(): return await reply(u,"Vänta tills backtestet är klart.")
                return await reply(u,"V15 testas först. Inga nya mockpositioner öppnas. Kör /backtest 120.")
            elif cmd=="engine_off":
                e.on=False; e.save(); await reply(u,"ENGINE OFF. Öppna positioner övervakas fortfarande.")
            elif cmd=="stake":
                if args:
                    value=float(args[0].replace(",","."))
                    if not math.isfinite(value) or not 1<=value<=100000: raise ValueError("Använd /stake 100")
                    e.stake=value; e.save()
                await reply(u,f"Stake: {e.stake:.2f} USDT. Använd /stake 100")
            elif cmd=="maxpos":
                if args:
                    value=int(args[0])
                    if not 1<=value<=20: raise ValueError("Använd /maxpos 5")
                    e.maxpos=value; e.save()
                await reply(u,f"Max: {e.maxpos}. Använd /maxpos 5")
            elif cmd=="coins":
                if args:
                    if e.positions: raise ValueError("Stäng öppna positioner innan coinlistan ändras.")
                    vals=list(dict.fromkeys(normalize_symbol(x) for x in args))
                    if not 1<=len(vals)<=25: raise ValueError("Välj 1–25 coins")
                    e.coins=vals; e.save()
                await reply(u,"Coins:\n"+"\n".join(e.coins)+"\nÄndra: /coins BTC ETH SOL")
            elif cmd=="open":
                lines=[f'{sym}\nEntry {p["entry"]:.8g} | SL {p["stop"]:.8g}\n'
                       f'2R {p["entry"]+2*(p["entry"]-p["initial_stop"]):.8g} | Trail {"ON" if p["active"] else "OFF"}'
                       for sym,p in e.positions.items()]
                await reply(u,"\n\n".join(lines) or "Inga öppna mocktrades.")
            elif cmd=="trades":
                rows=read_csv(MOCK)[-10:]
                await reply(u,"\n".join(f'{r["symbol"]} {float(r["net_pnl"]):+.4f} USDT | {r.get("reason","")}' for r in reversed(rows)) or "Ingen historik.")
            elif cmd=="stats":
                path=BT_TRADES if args and args[0]=="backtest" else MOCK
                if path==BT_TRADES and recover_result(allow_log=not running()) is None: raise ValueError("Backtest inte färdigt.")
                rows=read_csv(path)
                if path==BT_TRADES:
                    lines=[]
                    for v in sorted({r.get("variant") or "UNKNOWN" for r in rows}):
                        g=metrics([r for r in rows if r.get("variant")==v]); lines.append(f'{v}: {g["trades"]} trades | {g["net"]:+.4f} USDT')
                    return await reply(u,"\n".join(lines) or "Inga trades.")
                m=metrics(rows); n=m["trades"]
                lines=[f'Historik: {path.name}\nTrades {n} | WR {100*m["wins"]/n if n else 0:.2f}% | Netto {m["net"]:+.4f}']
                for field in ("symbol","setup","reason"):
                    for k in sorted({r.get(field) or "UNKNOWN" for r in rows}):
                        group=[r for r in rows if (r.get(field) or "UNKNOWN")==k]; g=metrics(group)
                        lines.append(f'{k}: {g["trades"]} | {g["net"]:+.4f} USDT')
                await reply(u,"\n".join(lines))
            elif cmd=="reset":
                if e.positions: raise ValueError("Kan inte nollställa med öppna positioner.")
                if args!=["confirm"]: return await reply(u,"/reset confirm nollställer statistiken, inte CSV.")
                e.stats=dict(trades=0,wins=0,losses=0,net=0.); e.save()
                await reply(u,"Statistik nollställd. CSV behålls.")
            elif cmd=="backtest":
                if running(): return await reply(u,"Backtest kör redan.")
                existing=load_job()
                force=bool(args and args[-1].lower()=="new")
                if force: args=args[:-1]
                if existing and existing["status"]!="done" and not force:
                    return await reply(u,"Det finns ett sparat oavslutat test. Kör /backtest_resume för att fortsätta, eller /backtest 120 new för ett nytt test.")
                days=int(args[0]) if args else 120
                if not 10<=days<=120: raise ValueError("Använd /backtest 120 (10–120 dagar)")
                options=args[1:]
                make_charts=True; end_date=None
                for opt in options:
                    if opt.lower() in ("charts","nocharts"): make_charts=opt.lower()=="charts"
                    elif end_date is None:
                        end_date=int(datetime.strptime(opt,"%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
                        if end_date>time.time(): raise ValueError("Slutdatum får inte ligga i framtiden.")
                    else: raise ValueError("Använd /backtest 120 [YYYY-MM-DD] [charts|nocharts] [new]")
                e.on=False; e.save()
                job=new_job(days,e.stake,e.coins,e.maxpos,make_charts,end_date)
                for old in (BT_RESULT,BT_TRADES,BT_COMPARE,BT_SIGNALS,BT_REJECTIONS,CHART_INDEX,CHART_ZIP):
                    old.unlink(missing_ok=True)
                BT_LOG.write_text("",encoding="utf-8")
                durable_json(JOB_FILE,job)
                launch(job)
                await reply(u,f"BACKTEST V15 STARTAT\n{days} dagar | {len(e.coins)} coins | {len(VARIANTS)} modeller\nSparpunkter aktiva. Mock engine pausad. Grafer: {'JA' if make_charts else 'NEJ'} | /backtest_status")
            elif cmd=="backtest_resume":
                if running(): return await reply(u,"Backtest kör redan vidare.")
                job=load_job()
                if not job or job["status"]=="done":
                    return await reply(u,"Inget oavslutat V15-test. Kör /backtest 120.")
                e.on=False; e.save()
                job_progress(job,status="queued",error=None)
                launch(job)
                await reply(u,f"ÅTERUPPTAR SAMMA TEST\n{job['days']} dagar | {len(job['symbols'])} coins\nSparade candles, signaler och modellresultat återanvänds. /backtest_status")
            elif cmd=="backtest_status":
                active=running()
                ready=recover_result(allow_log=not active) is not None
                job=load_job()
                state="RESULTAT KLART (grafer kan pågå)" if ready else "KÖR" if active else "AVBRUTET – /backtest_resume" if job and job["status"]!="done" else "KLAR/STOPPAD"
                if job:
                    state+=f"\nFas: {job.get('phase','-')} | Coins {job.get('completed_coins',0)}/{len(job['symbols'])} | Modellsteg {job.get('completed_models',0)}/{2*len(VARIANTS)}"
                    if job.get("error"): state+="\nFel: "+job["error"]
                await reply(u,state+"\n"+tail_log(BT_LOG,3000))
            elif cmd=="backtest_result":
                d=recover_result(allow_log=not running())
                if d is None: return await reply(u,"Inget komplett resultat ännu. /backtest_status")
                text=f'BACKTEST V15\nVald på träning: {d.get("selected_train","-")}\nValidering: {d.get("validation_days","-")} dagar\n'
                for r in d.get("comparison",[]):
                    text+=f'\n{r["variant"]}\nTräning {r["train_net"]:+.2f} | Test {r["val_net"]:+.2f} USDT\nTrades {r["val_trades"]} | WR {r["val_winrate"]:.2f}% | PF {r["val_pf"]} | Omritningar {r.get("val_redraws",0)} | R {r.get("val_avg_r")} | Flaggor {r.get("val_flags",0)} | Låsta {r.get("val_locked",0)}'
                if d.get("recovered"): text+="\nÅterställt från sparad "+("logg" if d.get("recovery_source")=="log" else "CSV")+"."
                await reply(u,text+"\n\nIngen strategi aktiveras automatiskt. /export_backtest | /charts")
            elif cmd in ("charts","chart","export_charts"):
                if not CHART_INDEX.exists():
                    return await reply(u,"Grafer saknas eller byggs. /backtest_status visar fasen. Grafer skapas automatiskt vid /backtest 120.")
                items=json.loads(CHART_INDEX.read_text())
                if cmd=="export_charts": return await export(u,[CHART_ZIP])
                if not items: return await reply(u,"Inga affärer att visa.")
                if cmd=="charts" or not args:
                    query=args[0].upper() if args and not args[0].isdigit() else None
                    if query:
                        items=[x for x in items if x["symbol"].split("-")[0]==query or x["symbol"]==query or query in x["variant"].upper()]
                    page=int(args[1] if query and len(args)>1 else args[0] if args and not query else 1)
                    if page<1: raise ValueError("Använd /charts XRP 1 eller /charts 1")
                    lines=[f'{x["id"]}: {x["symbol"]} | {x["variant"]} | {x["entry_time"][:16]}Z | {x["net"]:+.3f} USDT | {x.get("period","validation")}' for x in items[(page-1)*15:page*15]]
                    return await reply(u,f"Grafer: {len(items)} | Sida {page}\n"+"\n".join(lines)+"\nAnvänd /chart ID eller /charts XRP 2")
                ix=int(args[0]); item=next((x for x in items if x["id"]==ix),None)
                if item is None: raise ValueError("Graf saknas. Kör /charts")
                with (CHART_DIR/item["file"]).open("rb") as f:
                    await u.effective_message.reply_photo(photo=f,caption=f'{item["symbol"]} | {item["variant"]} | {item["net"]:+.3f} USDT\nEntry: {item["entry_time"]}\nExit: {item["exit_time"]}\nMFE netto: {item["net_mfe_pct"]:+.2f}%')
            elif cmd=="export_trades": await export(u,[MOCK])
            elif cmd=="export_backtest": await export(u,[BT_TRADES,BT_COMPARE,BT_RESULT,BT_SIGNALS,BT_REJECTIONS])
            elif cmd=="export_all": await export(u,[MOCK,BT_TRADES,BT_COMPARE,BT_RESULT,BT_SIGNALS,BT_REJECTIONS])
        except (ValueError,TypeError) as ex: await reply(u,str(ex) or "Ogiltigt värde.")
        except Exception as ex:
            log.exception("Command %s",cmd)
            await reply(u,"Fel: "+type(ex).__name__+". Kontrollera loggen.")
    app=Application.builder().token(token).post_init(post_init).post_shutdown(post_stop).build()
    for name in ("start","status","pnl","engine_on","engine_off","stake","maxpos","coins",
                 "open","trades","stats","reset","backtest","backtest_status","backtest_result","backtest_resume",
                 "export_trades","export_backtest","export_all","charts","chart","export_charts"):
        app.add_handler(CommandHandler(name,command))
    app.run_polling()

if __name__=="__main__":
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    # Same stable absolute directory for both parent and worker. If no volume
    # is configured, keep an existing legacy directory, else use script directory.
    original=Path.cwd()
    configured=os.getenv("BOT_DATA_DIR")
    storage=Path(configured).expanduser().resolve() if configured else (original if any((original/p).exists() for p in (STATE,OWNER_FILE,JOB_FILE)) else ROOT)
    private_dir(storage)
    # First migration to an explicitly configured persistent volume. Do not
    # overwrite existing saved owner, state, history or result files.
    if configured and storage!=original:
        import shutil
        for path in (STATE,OWNER_FILE,MOCK,BT_RESULT,BT_TRADES,BT_COMPARE,BT_SIGNALS,BT_REJECTIONS):
            source=original/path; dest=storage/path
            if source.is_file() and not dest.exists():
                tmp=dest.with_name(dest.name+".migrate")
                shutil.copyfile(source,tmp); os.chmod(tmp,0o600); tmp.replace(dest)
    os.chdir(storage)
    if len(sys.argv)>1 and sys.argv[1]=="--backtest-job":
        run_saved_job(sys.argv[2])
    elif len(sys.argv)>1 and sys.argv[1]=="--backtest":
        days,stake,symbols,maxpos=int(sys.argv[2]),float(sys.argv[3]),sys.argv[4].split(","),int(sys.argv[5])
        if worker_running(): raise RuntimeError("Backtest worker already running")
        if (existing:=load_job()) and existing["status"]!="done":
            raise RuntimeError("Unfinished job: resume with --backtest-job "+existing["job_id"])
        job=new_job(days,stake,[normalize_symbol(x) for x in symbols],maxpos,not (len(sys.argv)>6 and sys.argv[6]=="nocharts"))
        for old in (BT_RESULT,BT_TRADES,BT_COMPARE,BT_SIGNALS,BT_REJECTIONS,CHART_INDEX,CHART_ZIP):
            old.unlink(missing_ok=True)
        durable_json(JOB_FILE,job)
        run_saved_job(job["job_id"])
    else:
        run()
