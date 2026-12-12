"""Launch the panel in the default browser once the local server is ready."""
import threading
import time
import urllib.request
import webbrowser
import uvicorn

URL='http://127.0.0.1:8767/'


def ready():
    try:
        direct=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with direct.open(URL,timeout=.7) as f:
            return b'<title>DriverLab' in f.read(2048)
    except OSError:
        return False


def show():
    for _ in range(90):
        if ready():
            webbrowser.open(URL)
            return
        time.sleep(.5)


if __name__=='__main__':
    if ready():
        webbrowser.open(URL)
    else:
        print('DriverLab   '+URL+'   |   Для остановки нажмите Ctrl+C',flush=True)
        threading.Thread(target=show,daemon=True).start()
        uvicorn.run('service:app',host='127.0.0.1',port=8767,ws_max_size=3000000,access_log=False)
