"""Synchronize the Pilot settings UI and the supported twist schedulers only."""
from pathlib import Path
import os, sys, json, hashlib, shutil, tempfile

ROOT = Path(__file__).resolve().parent
UI = ROOT / 'ui' if (ROOT / 'ui').is_dir() else ROOT.parents[1]/'voice_assistant_web/frontend'
FRONT = Path('voice_assistant_web/frontend')
MODERN = ('src/App.tsx','src/ActiveCheckpoint.tsx','src/HighLevelPanel.tsx','src/SolPromptPanel.tsx',
          'src/ValueMonitorPanel.tsx','src/components/VoicePanel.tsx','src/pilot-theme.css')
COMMON = ('src/PilotSettings.tsx','src/pilot-settings.css','src/components/ExposureControl.tsx',
          'src/components/PilotIcon.tsx','vite.config.ts')
HOOK = 'from openpi.serving import pilot_sol_preferences'
LEGACY_CSS = """
.pilot-settings {
  --pilot-line:#e3e4e7; --pilot-card:white; --pilot-ink:#17191b; --pilot-muted:#606469;
  --pilot-primary:#222; --pilot-hover:#f2f2f2; --pilot-selected:#ddd;
}
.pilot-settings .conditioning-close { width:32px; height:32px; padding:0; display:grid; place-items:center; }
.pilot-settings .conditioning-close::before { content:'×'; font-size:22px; }
.pilot-settings .pilot-segment { display:flex; gap:4px; }
.pilot-settings .pilot-segment button[aria-pressed=true] { background:#212121; color:white; }
"""


def legacy(app):
    if 'import { PilotSettings }' in app:
        return app
    out = (UI/'src/App.tsx').read_text()
    layout = out[out.index('  const [cameraView,'):out.index('  const [toolsOpen,')]
    marker = "  const [cameraView, setCameraView] = useState<'focus' | 'quad'>('quad')"
    start = '<label className="language-switch">'
    if app.count(marker) != 1 or app.count(start) != 1:
        raise ValueError('Unknown legacy toolbar')
    app = "import { PilotSettings } from './PilotSettings'\n" + app.replace(marker,layout)
    app = app.replace("import { SolFastControl } from './components/SolFastControl'\n",'')
    app = app.replace('controls={<SolFastControl language={language} />}','')
    app = app.replace(start, """<button type="button" className="ghost-button" aria-haspopup="dialog"
            onClick={() => setSettingsOpen(true)}>{language === 'ja' ? '設定' : 'Settings'}</button>
          {settingsOpen && <PilotSettings language={language} cameraView={cameraView}
            changeView={setCameraView} close={() => setSettingsOpen(false)} />}
          """ + start)
    return app.replace('onCameraViewChange={setCameraView}', '''onCameraViewChange={async view => {
            try {
              const r = await fetch('/api/value-monitor/settings', {method:'PUT',
                headers:{'Content-Type':'application/json','X-Pilot-Settings':'1'},
                body:JSON.stringify({layout:view})})
              if (r.ok) setCameraView((await r.json()).layout)
              else setSettingsOpen(true)
            } catch { setSettingsOpen(true) }
          }}''')


def scheduler(s):
    if HOOK in s:
        return s
    if 'def read_live_sol(' in s:
        # Remove the old single-session reader and its update block.
        a=s.index('LIVE_SETTINGS = Path(')
        b=s.index('    return float(interval), tier',a)+len('    return float(interval), tier')
        s=s[:a]+s[b:]
        s=s[:s.index('        # Check at most five')]+s[s.index('        if now - self.last_submit < self.interval'):]
        s=s.replace('        self.settings_checked_at = -math.inf\n','')
    else:
        s=s.replace('task, images, frames, domain):','task, images, frames, domain, service_tier=None):')
        s=s.replace('"service_tier": self.service_tier,','"service_tier": service_tier or self.service_tier,')
        s=s.replace('frames=frames, domain=domain)','frames=frames, domain=domain, service_tier=self.backend.service_tier)')
    start='        self.pending = {}'
    tick='        if now - self.last_submit < self.interval'
    assert all(s.count(k)==1 for k in (start,tick,'service_tier=self.backend.service_tier','service_tier or self.service_tier'))
    s=s.replace(start,'''        from openpi.serving import pilot_sol_preferences
        self._pilot = pilot_sol_preferences
        self._pilot.register(backend.archive.session)
        self._pilot_checked = -math.inf
        self.pending = {}''')
    s=s.replace(tick,'''        # Only affect future submissions. Preserve the tier of each queued request.
        if now - self._pilot_checked >= .2:
            self._pilot_checked = now
            saved = self._pilot.preferences()
            if saved:
                self.interval, self.backend.service_tier = saved
''' + tick)
    compile(s,'scheduler','exec')
    return s


def changes(root):
    frontend = root/FRONT
    app=(frontend/'src/App.tsx').read_text()
    modern='className="app-shell"' in app and 'PilotIcon' in app
    result = {FRONT/name: (UI/name).read_bytes() for name in COMMON + (MODERN if modern else ())}
    if not modern:
        result[FRONT/'src/App.tsx']=legacy(app).encode()
        result[FRONT/'src/pilot-settings.css']+=LEGACY_CSS.encode()
        # Older layouts embedded controls inside the grid or high-level result.
        for name, component in [('components/CameraGrid.tsx', 'ExposureControl'), ('HighLevelPanel.tsx', 'SolFastControl')]:
            path = FRONT/'src'/name
            if not (root/path).exists():
                continue
            source = (root/path).read_text()
            if '<'+component in source:
                result[path] = ''.join(line for line in source.splitlines(keepends=True)
                    if '<'+component not in line and 'import { '+component+' }' not in line).encode()
        for name in ('RecordingPanel','HighLevelPanel'):
            path=FRONT/'src'/(name+'.tsx')
            if ('<'+name) in app and not (root/path).exists():
                result[path]=(ROOT/'legacy'/path.name).read_bytes()
                if name=='HighLevelPanel':
                    result[path.with_name('high-level.css')]=(ROOT/'legacy/high-level.css').read_bytes()
    for f in ('three_twist_sol.py','six_twist_sol.py'):
        path=Path('src/openpi/serving')/f
        if (root/path).is_file() and '/high-level-data' in (root/'docker-compose.yml').read_text():
            result[path]=scheduler((root/path).read_text()).encode()
            result[path.with_name('pilot_sol_preferences.py')]=(ROOT/'host/pilot_sol_preferences.py').read_bytes()
    return result


def digest(b):
    return hashlib.sha256(b).hexdigest()


def apply(root, files, backup, write):
    modified={}
    for path,data in sorted(files.items(),key=lambda p:p[0].name=='App.tsx'):
        p=root/path
        if p.is_symlink() or root.resolve() not in p.resolve().parents:
            raise ValueError(p)
        before=p.read_bytes() if p.is_file() else None
        if before==data:continue
        modified[str(path)]=[digest(before) if before is not None else None,digest(data)]
        if not write:continue
        old=backup/digest(str(root).encode())[:15]/path
        if before is not None and not old.exists():
            old.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,old)
        with tempfile.NamedTemporaryFile('wb',dir=p.parent,delete=False) as f:
            f.write(data)
        os.chmod(f.name,0o644)
        os.replace(f.name,p)
    if write:assert all((root/path).read_bytes()==data for path,data in files.items())
    return modified


if __name__=='__main__':
    host=sys.argv[1]
    write='--apply' in sys.argv
    inventory=json.load(open('inventory-'+host+'.json'))
    roots={Path(r['path']) for r in inventory}
    for root in sorted(roots):
        try:
            files=changes(root)
            if '--sample' in sys.argv:
                out=Path('samples')/digest((root/FRONT/'src/App.tsx').read_bytes())[:10]
                if not out.exists():
                    shutil.copytree(root/FRONT/'src',out/FRONT/'src')
                    for name in ['tsconfig.json','index.html','package.json']:
                        shutil.copy2(root/FRONT/name,out/FRONT/name)
                    apply(out,{k:v for k,v in files.items() if FRONT in k.parents},Path('before-samples'),True)
            diff=apply(root,files,Path('before-global'),write)
            print(json.dumps(dict(path=str(root),changed=diff,sol=len(files)>0 and any(k.name=='pilot_sol_preferences.py' for k in files),verified=write)),flush=True)
        except Exception as exc:
            print(json.dumps(dict(path=str(root),error=repr(exc))),flush=True)
