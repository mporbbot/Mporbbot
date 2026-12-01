
"""MOMENTUM LONG mock bot. No private exchange keys or live order endpoints."""
import os, csv, json, time, asyncio, logging, math, subprocess, sys
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import requests
from telegram import Update, ReplyKeyboardMarkup
from telegram.ext import Application, CommandHandler

logging.basicConfig(level=logging.INFO)
logging.getLogger('httpx').setLevel(logging.WARNING)
log = logging.getLogger('momentum_mock')
STATE = Path('momentum_mock_state.json')
LOG = Path('momentum_mock_trades.csv')
BASE = 'https://api.kucoin.com'
PERIOD = {'1min':60, '5min':300}
HEADERS = ['time','symbol','entry','exit','stake','fees','net_pnl','reason','initial_stop']
KEYBOARD = ReplyKeyboardMarkup([['/status','/pnl','/open'],['/engine_on','/engine_off'],['/stake','/coins','/maxpos'],['/backtest','/backtest_status','/backtest_result'],['/trades','/reset']],resize_keyboard=True)
BT_PROCESS = None
BT_LOG = Path('momentum_backtest.log')
BT_RESULT = Path('momentum_backtest_results.json')

def stamp(): return datetime.now(timezone.utc).isoformat()
def ema(vals, period):
    if len(vals) < period: return None
    v = sum(vals[:period])/period
    for x in vals[period:]: v += (x-v)*2/(period+1)
    return v

@dataclass
class Position:
    symbol: str
    entry: float
    qty: float
    stake: float
    initial_stop: float
    stop: float
    highest: float
    active: bool
    opened: int
    atr: float
    setup: str

class Bot:
    def __init__(self):
        self.session=requests.Session()
        self.engine_on=False
        self.coins=['BTC-USDT','ETH-USDT','SOL-USDT','XRP-USDT','ADA-USDT',
                    'DOGE-USDT','LINK-USDT','AVAX-USDT','LTC-USDT','DOT-USDT']
        self.stake=100.0
        self.maxpos=5
        self.fee=0.001
        self.slippage=0.0002
        self.positions={}
        self.last_signal={}
        self.stats={'trades':0,'wins':0,'losses':0,'net':0.0}
        self.chat_id=None
        self._candle_cache={}
        self.cooldown={}
        self.scan={}
        self.load()

    def load(self):
        if not STATE.exists(): return
        try:
            d=json.loads(STATE.read_text())
            self.engine_on=False
            # Upgrade legacy default settings while preserving customized lists.
            saved_coins=d.get('coins',self.coins)
            self.coins=self.coins if saved_coins==['ETH-USDT'] else saved_coins
            self.stake=float(d.get('stake',self.stake))
            saved_maxpos=int(d.get('maxpos',self.maxpos))
            self.maxpos=5 if saved_maxpos==1 and saved_coins==['ETH-USDT'] else saved_maxpos
            self.positions={s:Position(**p) for s,p in d.get('positions',{}).items()}
            self.last_signal=d.get('last_signal',{})
            self.cooldown=d.get('cooldown',{})
            self.stats=d.get('stats',self.stats)
            self.chat_id=d.get('chat_id')
        except Exception: log.exception('Could not load state; engine remains OFF'); self.engine_on=False

    def save(self):
        data=dict(engine_on=self.engine_on,coins=self.coins,stake=self.stake,maxpos=self.maxpos,
                  positions={s:asdict(p) for s,p in self.positions.items()},last_signal=self.last_signal,
                  stats=self.stats,chat_id=self.chat_id,cooldown=self.cooldown)
        temp=STATE.with_suffix('.tmp')
        temp.write_text(json.dumps(data,indent=2))
        temp.replace(STATE)

    def get(self,endpoint,params):
        r=self.session.get(BASE+endpoint,params=params,timeout=12)
        r.raise_for_status()
        d=r.json()
        if d.get('code')!='200000' or d.get('data') is None: raise RuntimeError(str(d)[:200])
        return d['data']

    def candles(self,symbol,tf,count):
        end=int(time.time())
        key=(symbol,tf,count)
        cached=self._candle_cache.get(key)
        # Reuse complete candles until the next timeframe boundary.
        if cached is not None and cached[0]==end//PERIOD[tf]:
            return cached[1]
        raw=self.get('/api/v1/market/candles',{'symbol':symbol,'type':tf,
                     'startAt':end-PERIOD[tf]*(count+12),'endAt':end})
        rows=[]
        for c in reversed(raw):
            t=int(c[0])
            if t+PERIOD[tf]>end: continue
            rows.append(dict(time=t,open=float(c[1]),close=float(c[2]),high=float(c[3]),
                             low=float(c[4]),volume=float(c[5])))
        result=rows[-count:]
        self._candle_cache[key]=(end//PERIOD[tf],result)
        return result

    def ticker(self,symbol):
        d=self.get('/api/v1/market/orderbook/level1',{'symbol':symbol})
        last=float(d.get('price') or 0)
        bid=float(d.get('bestBid') or last)
        ask=float(d.get('bestAsk') or last)
        if min(last,bid,ask)<=0: raise RuntimeError('Invalid ticker')
        return last,bid,ask

    def signal(self,symbol):
        one=self.candles(symbol,'1min',100)
        five=self.candles(symbol,'5min',100)
        if not one or one[-1]['time']+60 < time.time()-90:
            self.scan[symbol]='STALE'; return None
        if self.last_signal.get(symbol)==one[-1]['time']: return None
        sig,reason=self.signal_from_history(one,five)
        self.scan[symbol]=reason
        return sig

    @staticmethod
    def signal_from_history(one,five):
        if len(one)<60 or len(five)<60: return None,'WARMUP'
        c=one[-1]; prev=one[-2]; price=c['close']
        closes=[x['close'] for x in five]
        fast=ema(closes,20); slow=ema(closes,50)
        if not fast>slow or price<slow: return None,'TREND'
        e=ema([x['close'] for x in one],20)
        atr=sum(max(one[i]['high']-one[i]['low'],abs(one[i]['high']-one[i-1]['close']),abs(one[i]['low']-one[i-1]['close'])) for i in range(len(one)-14,len(one)))/14
        if not .0005<=atr/price<=.008: return None,'ATR'
        avg=sum(x['volume'] for x in one[-21:-1])/20
        if avg<=0 or c['volume']<avg*.85: return None,'VOLUME'
        if c['close']<=c['open'] or c['high']-c['low']>3*atr: return None,'CANDLE'
        pullback=min(x['low'] for x in one[-5:-1])<=e+atr*.4 and price>e and price>prev['high']
        breakout=price>max(x['high'] for x in one[-9:-1]) and c['volume']>=avg*1.15
        if not (pullback or breakout) or price-e>3*atr: return None,'SETUP'
        distance=max(price*.0035,atr*1.8)
        if distance>price*.012: return None,'RISK'
        return dict(close=price,atr=atr,distance=distance,time=c['time'],setup='PULLBACK' if pullback else 'BREAKOUT'),'SIGNAL'

    def new_position(self,symbol,s,entry,now,stake):
        return Position(symbol,entry,stake/entry,stake,entry-s['distance'],entry-s['distance'],entry,False,now,s['atr'],s['setup'])

    def tighten(self,p,high):
        p.highest=max(p.highest,high)
        risk=p.entry-p.initial_stop
        be=p.entry*(1+self.fee)/((1-self.fee)*(1-self.slippage))
        if high>=p.entry+max(risk,p.entry*.0045):
            p.stop=max(p.stop,be+p.entry*.0003)
        if high>=p.entry+2*risk: p.active=True
        if p.active: p.stop=max(p.stop,be+p.entry*.0025,p.highest-max(p.atr*1.5,p.entry*.0025))

    def close(self,symbol,reason,bid):
        p=self.positions[symbol]
        exit_price=bid*(1-self.slippage)
        gross=p.qty*(exit_price-p.entry)
        fees=self.fee*(p.stake+p.qty*exit_price)
        net=gross-fees
        LOG.parent.mkdir(parents=True,exist_ok=True)
        fresh=not LOG.exists() or LOG.stat().st_size==0
        with LOG.open('a',newline='',encoding='utf-8') as f:
            w=csv.writer(f)
            if fresh: w.writerow(HEADERS)
            w.writerow([stamp(),symbol,p.entry,exit_price,p.stake,fees,net,reason,p.initial_stop])
        self.stats['trades']+=1
        self.stats['wins' if net>0 else 'losses']+=1
        self.stats['net']+=net
        self.cooldown[symbol]=int(time.time())+300
        del self.positions[symbol]
        self.save()
        return f'EXIT {symbol} | MOCK\nPris: {exit_price:.6f}\nNetto: {net:+.4f} USDT\nOrsak: {reason}'

    def step(self):
        messages=[]
        for symbol in list(self.positions):
            try:
                p=self.positions[symbol]; _,bid,_=self.ticker(symbol)
                if bid<=p.stop or time.time()-p.opened>=3600:
                    messages.append(self.close(symbol,'STOP/TRAIL' if bid<=p.stop else 'TIME',bid))
                else:
                    self.tighten(p,bid); self.save()
            except Exception: log.exception('Position error: %s',symbol)
        if not self.engine_on: return messages
        for symbol in self.coins:
            if len(self.positions)>=self.maxpos: break
            if symbol in self.positions or time.time()<self.cooldown.get(symbol,0): continue
            try:
                s=self.signal(symbol)
                if not s: continue
                self.last_signal[symbol]=s['time']; self.save()
                _,bid,ask=self.ticker(symbol)
                if (ask-bid)/ask>.0008 or ask<bid:
                    self.scan[symbol]='SPREAD'; continue
                entry=ask*(1+self.slippage)
                if abs(entry/s['close']-1)>.0015: continue
                p=self.new_position(symbol,s,entry,int(time.time()),self.stake)
                self.positions[symbol]=p; self.save()
                messages.append(f'ENTRY {symbol} | MOCK\n{s["setup"]} | {entry:.6f}\nSL: {p.stop:.6f} | 2R: {entry+2*(entry-p.stop):.6f}')
            except Exception: log.exception('Signal error: %s',symbol)
        return messages

    def status(self):
        n=self.stats['trades']; w=self.stats['wins']
        return (f'MOMENTUM LONG | MOCK\nEngine: {"ON" if self.engine_on else "OFF"}\nCoins: {", ".join(self.coins)}\nStake: {self.stake:.2f} | Max: {self.maxpos}\nTrades: {n} | Winrate: {100*w/n if n else 0:.1f}%\nNetto: {self.stats["net"]:+.4f} USDT\nÖppna: {len(self.positions)}\n'+'\n'.join(f'{k}: {v}' for k,v in self.scan.items()))

ENGINE=Bot()

async def start(update:Update,context):
    ENGINE.chat_id=update.effective_chat.id; ENGINE.save()
    await update.message.reply_text('MOMENTUM LONG – endast mocktrading.\n/start sparar chatten för ENTRY/EXIT-notiser.\n'+ENGINE.status(),reply_markup=KEYBOARD)

async def status(update,context): await update.message.reply_text(ENGINE.status(),reply_markup=KEYBOARD)
async def on(update,context):
    ENGINE.engine_on=True; ENGINE.save()
    await update.message.reply_text('MOCK ENGINE ON',reply_markup=KEYBOARD)
async def off(update,context):
    ENGINE.engine_on=False; ENGINE.save()
    await update.message.reply_text('ENGINE OFF. Inga nya entries. Öppna positioner övervakas.',reply_markup=KEYBOARD)
async def stake(update,context):
    if context.args:
        try:
            x=float(context.args[0]); assert math.isfinite(x) and 1<=x<=100000
            ENGINE.stake=x; ENGINE.save()
        except (ValueError,AssertionError): return await update.message.reply_text('Använd /stake 100')
    await update.message.reply_text(f'Stake: {ENGINE.stake:.2f} USDT',reply_markup=KEYBOARD)
async def coins(update,context):
    if context.args:
        if ENGINE.positions: return await update.message.reply_text('Vänta tills öppna positioner stängts.')
        symbols=[s.upper() for s in context.args]
        if len(symbols)>25 or any(not s.endswith('-USDT') or len(s)>25 for s in symbols):
            return await update.message.reply_text('Använd t.ex. /coins ETH-USDT BTC-USDT')
        ENGINE.coins=list(dict.fromkeys(symbols)); ENGINE.save()
    await update.message.reply_text('Coins: '+', '.join(ENGINE.coins),reply_markup=KEYBOARD)
async def maxpos(update,context):
    if context.args:
        try:
            x=int(context.args[0]); assert 1<=x<=20
            ENGINE.maxpos=x; ENGINE.save()
        except (ValueError,AssertionError): return await update.message.reply_text('Använd /maxpos 1')
    await update.message.reply_text(f'Max positioner: {ENGINE.maxpos}',reply_markup=KEYBOARD)
async def opened(update,context):
    if not ENGINE.positions: return await update.message.reply_text('Inga öppna mocktrades.',reply_markup=KEYBOARD)
    lines=[]
    for s,p in ENGINE.positions.items():
        lines.append(f'{s}: entry {p.entry:.6f}, SL {p.stop:.6f}, 2R {p.entry+2*(p.entry-p.initial_stop):.6f}, trail {"ON" if p.active else "OFF"}')
    await update.message.reply_text('\n'.join(lines),reply_markup=KEYBOARD)
async def pnl(update,context): await update.message.reply_text(ENGINE.status(),reply_markup=KEYBOARD)
async def trades(update,context):
    if not LOG.exists(): return await update.message.reply_text('Inga avslutade trades.',reply_markup=KEYBOARD)
    with LOG.open(encoding='utf-8') as f: rows=list(csv.DictReader(f))[-10:]
    await update.message.reply_text('\n'.join(f'{r["symbol"]} {float(r["net_pnl"]):+.4f} USDT ({r["reason"]})' for r in rows) or 'Inga trades',reply_markup=KEYBOARD)
async def reset(update,context):
    if ENGINE.positions: return await update.message.reply_text('Kan inte nollställa med öppna positioner.')
    ENGINE.stats={'trades':0,'wins':0,'losses':0,'net':0.0}; ENGINE.save()
    await update.message.reply_text('Statistik nollställd. CSV-historiken är kvar.',reply_markup=KEYBOARD)
async def backtest(update,context):
    global BT_PROCESS
    if BT_PROCESS is not None and BT_PROCESS.poll() is None:
        return await update.message.reply_text('Backtest kör redan. /backtest_status')
    try:
        days=int(context.args[0]) if context.args else 14
        if not 2<=days<=60: raise ValueError()
    except ValueError:
        return await update.message.reply_text('Använd /backtest 14 (2–60 dagar)')
    BT_RESULT.unlink(missing_ok=True)
    with BT_LOG.open('w',encoding='utf-8') as out:
        BT_PROCESS=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--backtest',str(days),
                str(ENGINE.stake),','.join(ENGINE.coins),str(ENGINE.maxpos)],stdout=out,stderr=subprocess.STDOUT)
    await update.message.reply_text(f'Momentum-backtest startat: {days} dagar, {len(ENGINE.coins)} coins. /backtest_status')

async def backtest_status(update,context):
    running=BT_PROCESS is not None and BT_PROCESS.poll() is None
    tail=BT_LOG.read_text(encoding='utf-8')[-3200:] if BT_LOG.exists() else 'Ingen logg ännu.'
    await update.message.reply_text(('KÖR\n' if running else 'STOPPAD/KLAR\n')+tail)

async def backtest_result(update, context):
    if BT_PROCESS is not None and BT_PROCESS.poll() is None:
        return await update.message.reply_text(
            "Backtest kör fortfarande. Se /backtest_status"
        )
    if not BT_RESULT.exists():
        return await update.message.reply_text(
            "Inget färdigt resultat. Se /backtest_status"
        )
    try:
        d = json.loads(BT_RESULT.read_text(encoding="utf-8"))
        await update.message.reply_text(json.dumps(d,ensure_ascii=False,indent=2)[:3900],reply_markup=KEYBOARD)
    except (KeyError, ValueError, TypeError, json.JSONDecodeError) as e:
        await update.message.reply_text(f"Felaktigt backtestresultat: {e}")

async def loop(app):
    await asyncio.sleep(3)
    while True:
        try:
            messages=await asyncio.to_thread(ENGINE.step)
            if ENGINE.chat_id:
                for m in messages: await app.bot.send_message(chat_id=ENGINE.chat_id,text=m)
        except Exception: log.exception('Engine loop error')
        await asyncio.sleep(10)
async def post_init(app): app.bot_data['engine_task']=asyncio.create_task(loop(app))
async def post_shutdown(app):
    task=app.bot_data.get('engine_task')
    if task: task.cancel()

def main():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError: pass
    token=os.getenv('TELEGRAM_TOKEN') or os.getenv('BOT_TOKEN')
    if not token: raise RuntimeError('Missing TELEGRAM_TOKEN or BOT_TOKEN')
    app=Application.builder().token(token).post_init(post_init).post_shutdown(post_shutdown).build()
    for name,fn in [('start',start),('status',status),('pnl',pnl),('open',opened),('trades',trades),
                    ('engine_on',on),('engine_off',off),('stake',stake),('coins',coins),
                    ('maxpos',maxpos),('reset',reset),('backtest',backtest),('backtest_status',backtest_status),('backtest_result',backtest_result)]: app.add_handler(CommandHandler(name,fn))
    app.run_polling()
def historical(bot,symbol,tf,start,end):
    step=PERIOD[tf]; rows={}
    for cursor in range(start,end,step*1400):
        raw=bot.get('/api/v1/market/candles',dict(symbol=symbol,type=tf,startAt=cursor,endAt=min(end,cursor+step*1400)))
        for c in raw:
            t=int(c[0])
            if t+step<=end: rows[t]=dict(time=t,open=float(c[1]),close=float(c[2]),high=float(c[3]),low=float(c[4]),volume=float(c[5]))
        time.sleep(.15)
    return sorted(rows.values(),key=lambda x:x['time'])

def run_backtest(days,stake,symbols,maxpos):
    from bisect import bisect_right
    bot=Bot(); end=int(time.time())//300*300; start=end-days*86400
    events={}; data={}; trades=[]; positions={}; cooldown={}
    for sym in symbols:
        one=historical(bot,sym,'1min',start-7200,end)
        five=historical(bot,sym,'5min',start-36000,end)
        if len(one)<days*1440*.95 or len(five)<days*288*.95: raise RuntimeError('Incomplete data '+sym)
        data[sym]=(one,five,[x['time']+300 for x in five])
        for i,c in enumerate(one):
            if c['time']>=start: events.setdefault(c['time'],[]).append((sym,i))
        print(sym,len(one),len(five),flush=True)
    def finish(sym,p,px,t,reason):
        px*=1-.0004 # assumed half spread plus slippage
        net=p.qty*(px-p.entry)-bot.fee*(p.stake+p.qty*px)
        trades.append(dict(symbol=sym,entry_time=p.opened,exit_time=t,entry=p.entry,exit=px,net=net,reason=reason))
        del positions[sym]; cooldown[sym]=t+360
    for t,batch in sorted(events.items()):
        # Entries at bar open, before any intrabar exits free slots.
        for sym,i in batch:
            if len(positions)>=maxpos: break
            if sym in positions or t<cooldown.get(sym,0) or i<100: continue
            one,five,ht=data[sym]; c=one[i]
            if one[i-1]['time']!=t-60: continue
            h=bisect_right(ht,t)
            sig,_=bot.signal_from_history(one[i-100:i],five[max(0,h-100):h])
            if not sig: continue
            entry=c['open']*1.0004
            if abs(entry/sig['close']-1)>.0015: continue
            positions[sym]=bot.new_position(sym,sig,entry,t,stake)
        for sym,i in batch:
            if sym not in positions: continue
            p=positions[sym]; c=data[sym][0][i]
            if c['low']<=p.stop: finish(sym,p,min(c['open'],p.stop),t,'STOP')
            elif t-p.opened>=3600: finish(sym,p,c['close'],t,'TIME')
            else: bot.tighten(p,c['high']*.9998)
    for sym,p in list(positions.items()): finish(sym,p,data[sym][0][-1]['close'],end,'END')
    equity=peak=dd=0; wins=0
    for r in trades:
        equity+=r['net']; wins+=r['net']>0; peak=max(peak,equity); dd=max(dd,peak-equity)
    result=dict(days=days,trades=len(trades),wins=wins,winrate=round(100*wins/max(1,len(trades)),2),net_usdt=round(equity,4),max_realized_drawdown=round(dd,4),trades_per_day=round(len(trades)/days,2),maxpos=maxpos,stake=stake)
    with Path('momentum_backtest_trades.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['symbol','entry_time','exit_time','entry','exit','net','reason']); w.writeheader(); w.writerows(trades)
    BT_RESULT.write_text(json.dumps(result,indent=2)); print(result,flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--backtest': run_backtest(int(sys.argv[2]),float(sys.argv[3]),sys.argv[4].split(','),int(sys.argv[5]))
    else: main()
