"""Exact tray path: right click -> menu item -> dialog Yes, with ONNX Runtime busy and the window open."""
import ctypes, json, os, subprocess, sys, tempfile, textwrap, time, urllib.request
from pathlib import Path
APP = r'''
import sys, threading, time, os
from pathlib import Path
home, port, mode = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
os.environ["MEDIAKING_HOME"]=str(home)
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, TensorProto as T
import mediaking.engine as engine, mediaking.server as server, mediaking.tray as tray
W=helper.make_tensor("w",T.FLOAT,[64,3,7,7],np.random.rand(64*3*49).astype("f"))
W2=helper.make_tensor("w2",T.FLOAT,[64,64,7,7],np.random.rand(64*64*49).astype("f"))
g=helper.make_graph([helper.make_node("Conv",["x","w"],["a"]),helper.make_node("Conv",["a","w2"],["y"])],"g",
 [helper.make_tensor_value_info("x",T.FLOAT,[1,3,640,640])],[helper.make_tensor_value_info("y",T.FLOAT,None)],[W,W2])
m=helper.make_model(g,opset_imports=[helper.make_opsetid("",13)]); m.ir_version=8
s=ort.InferenceSession(m.SerializeToString(),providers=["CPUExecutionProvider"])
def busy(self, folders, **kw):
    print("BUSY",flush=True); n=0
    while True:
        kw["checkpoint"](); s.run(None,{"x":np.random.rand(1,3,640,640).astype("f")}); n+=1
        kw["progress"]({"stage":"photos","done":n,"total":9999})
engine.MediaEngine.index=busy
real=os._exit
def ex(code):
    print("CALL_EXIT %.3f %s"%(time.time(),threading.current_thread().name),flush=True)
    if mode=="terminate":
        import ctypes
        k=ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype=ctypes.c_void_p; k.TerminateProcess.argtypes=[ctypes.c_void_p,ctypes.c_uint]
        k.TerminateProcess(k.GetCurrentProcess(),0)
    real(code)
os._exit=ex
orig=tray.TrayController.start_background
def start(self):
    r=orig(self); icon=self._icon
    from pystray._util import win32
    def go():
        while "BUSY2" not in flag: time.sleep(.1)
        items=[i for i in icon.menu]; 
        win32.TrackPopupMenuEx=lambda *a: len(icon._menu_handle[1])
        ctypes.windll.user32.PostMessageW(icon._hwnd, win32.WM_NOTIFY,0,win32.WM_RBUTTONUP)
        for _ in range(100):
            h=ctypes.windll.user32.FindWindowW(None,"MediaKing 正在后台运行")
            if h: break
            time.sleep(.1)
        time.sleep(3); print("DIALOG",h,time.time(),flush=True)
        ctypes.windll.user32.PostMessageW(h,0x111,6,0)
    threading.Thread(target=go,daemon=True).start()
    return r
import ctypes
flag=set(); tray.TrayController.start_background=start
def later():
    time.sleep(12); flag.add("BUSY2")
threading.Thread(target=later,daemon=True).start()
raise SystemExit(server.serve_app(db_path=home/"index.db",port=port,open_browser=True,tray=True,ui_mode="window"))
'''
for mode in sys.argv[1].split(","):
    for i in range(int(sys.argv[2])):
        home=Path(tempfile.mkdtemp()); (home/"p").mkdir(); port=18800+i
        log=open(home/"log","w+b"); t0=time.time()
        p=subprocess.Popen([sys.executable,"-X","utf8","-c",APP,str(home),str(port),mode],stdout=log,stderr=log)
        while time.time()-t0<40:
            try:
                r=urllib.request.Request(f"http://127.0.0.1:{port}/api/index",json.dumps({"folders":[str(home/"p")]}).encode(),{"Content-Type":"application/json"})
                urllib.request.urlopen(r,timeout=5); break
            except OSError: time.sleep(.3)
        hang=False
        try: p.wait(90)
        except subprocess.TimeoutExpired: hang=True
        end=time.time(); txt=(home/"log").read_text("utf-8",errors="replace")
        call=[float(l.split()[1]) for l in txt.splitlines() if l.startswith("CALL_EXIT")]
        dlg=[float(l.split()[2]) for l in txt.splitlines() if l.startswith("DIALOG")]
        print(mode,i,"HANG" if hang else f"rc={p.returncode}","yes->gone",round(end-dlg[0],2) if dlg else None,"exitcall->gone",round(end-call[0],2) if call else None,"instance left",(home/"instance.json").exists(),flush=True)
        if hang or i==0 or not dlg: print(txt[-2500:],flush=True)
        if hang: p.kill()
