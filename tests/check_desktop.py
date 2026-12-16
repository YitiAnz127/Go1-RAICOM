"""Exercise the actual desktop path in a hidden window on an OpenGL-capable host."""
import time
from src.viewer.desktop import Desktop, Qt, W
from src.viewer.catalog import parse
from PyQt5.QtTest import QTest


def main():
    app = W.QApplication([])
    app.setQuitOnLastWindowClosed(False)
    player = Desktop(parse([]))
    player.setAttribute(Qt.WA_DontShowOnScreen, True)
    player.resize(1200,760)
    player.show()

    def until(ok, timeout=18):
        deadline = time.perf_counter() + timeout
        while not ok():
            app.processEvents()
            if player.detail:
                raise RuntimeError(player.detail)
            if time.perf_counter()>deadline:
                raise TimeoutError(f"Scene {player.args.scene.number} did not update")
            time.sleep(.003)

    try:
        for n in (1,2,3,4,5,6,7,8,0,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23):
            previous = player.run.worker
            if n != 1:
                player.choose(n)
                assert not previous.is_alive()
            until(lambda: player.cam is not None and player.cam.frame is not None)
            until(lambda: player.cam.frame.t >= .12)
            assert not player.viewport.image.isNull()
            assert player.viewport.image.width() >= 400
            frame = player.cam.frame.t
            QTest.keyClick(player,Qt.Key_P)
            assert player.paused
            QTest.keyClick(player,Qt.Key_Right)
            until(lambda:player.cam.frame.t > frame)
            assert abs(player.cam.frame.t-frame-.02) < 1.e-6
            QTest.keyClick(player,Qt.Key_C)
            assert player.cam.index == 1
            if n in (0,9):
                player.toggle()
                QTest.keyClick(player,Qt.Key_W)
                until(lambda:player.cam.frame.command[0] > 0)
                QTest.keyClick(player,Qt.Key_Space)
                until(lambda:player.cam.frame.command[0]==0)
            else:
                player.seek(1)
                assert player.index==1
            if n == 15:
                player.seek(100000)
                assert player.cam.frame.command == ("Fall","Stable")
                player.reset()
                until(lambda:player.index > 2)
            print(f"{n:02}  {player.args.scene.title}  OK",flush=True)
        player.start(parse(["--case","sidewalk","--seconds","0.3"]))
        until(lambda:bool(player.finished))
        assert player.paused and player.index==14
        player.toggle()
        until(lambda:player.index>0)
        assert player.index < 14
        last = player.run.worker
    finally:
        player.close()
        app.processEvents()
    assert player.run is None and player.cam is None and not last.is_alive()
    print("Desktop player closed cleanly.")


if __name__ == "__main__":
    main()
