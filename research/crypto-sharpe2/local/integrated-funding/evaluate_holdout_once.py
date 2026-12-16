import json,runpy
from pathlib import Path
import naughty as nt
out = Path(__file__).resolve().parent
ns = runpy.run_path(str(out / "strategy.py"))
params={'smooth':42,'momentum_weight':0.5,'lowvol_weight':0.25,'top_n':3,'rebalance':'4d','universe_top':0,'rank_window':42}
s=ns['integrated_funding'](**params)
res=nt.run(s,timeframe='4h',symbols=ns['SYMBOLS'],start='2026-01-01',end='2026-12-01')
nt.validation.ReturnLedger.from_runs(res,code_version='local-holdout').save(out/'holdout_returns.parquet')
diag=res.diagnose()
meta={'params':params,'sharpe':diag['sharpe'],'total_return':diag['total_return'],'cagr':diag['cagr'],'max_drawdown':diag['max_drawdown'],'trade_count':diag['trade_count'],'turnover':diag['turnover'],'fee_drag_pct':diag.get('fee_drag_pct'),'total_funding_pnl':diag.get('total_funding_pnl'),'summary':res.summary()}
(out/'holdout.json').write_text(json.dumps(meta,indent=2,default=str))
print(json.dumps(meta,indent=2,default=str))
