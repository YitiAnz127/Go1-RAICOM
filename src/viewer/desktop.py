"""Native single-window Go1 viewer. The launcher never sends hardware commands."""
from queue import Empty
import sys
import time

# Load MuJoCo plugins before the Qt DLLs. Importing Qt first can produce
# WinError 1114 in a clean Windows venv even though headless runs succeed.
from src.viewer.camera import Camera, PAIR_VIEWS, VIEWS
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W
from PyQt5.QtCore import Qt

from src.viewer.catalog import BY_ID, FIELD, MANUAL, SKILLS, SURFACES, POLICIES, scene_args, policy_options
from src.viewer.stream import Run, Ready, Finish, replay_frame
from src.viewer.widgets import Scenes, Viewport, INK, TEAL, button, duration, icon, font


STYLE = """
QWidget { color:#18323a; font-family:'Microsoft YaHei UI'; font-size:14px; }
QMainWindow, #main { background:#eff3f4; }
#sidebar { background:#ffffff; border-right:1px solid #dbe5e7; }
#scenes { border:0; background:white; outline:0; }
#brand { font-size:18px;font-weight:600; }
#title { font-size:23px; font-weight:600; }
#hint { color:#52686f; font-size:13px; }
#note { color:#62787e; font-size:12px; }
#badge {color:#047768; background:#d6eee7; font-size:12px; font-weight:600; border-radius:5px; padding:4px 9px;}
#badge[experimental="true"] {background:#faebd6; color:#95591b;}
#card { background:white; border:1px solid #dce5e6; border-radius:12px; }
#clock {font-family:"Segoe UI"; font-size:15px; font-weight:600;}
QPushButton {background:white; border:1px solid #d7e1e3; border-radius:8px; padding:0 10px; font-size:13px;}
QPushButton:hover {background:#eaf5f3; border-color:#73b4aa;}
QPushButton:pressed {background:#cee8e3;}
QPushButton:disabled {color:#95a5a9; background:#f0f4f4;}
QPushButton#primary {border:0; background:#007d70; color:white; font-size:14px; font-weight:600; padding:0 16px;}
QPushButton#primary:hover {background:#00665d;}
QPushButton#primary:disabled {background:#8caeaa;}
QMenu {background:white;border:1px solid #d5e1e2; padding:5px;}
QMenu::item {padding:7px 25px 7px 20px;}
QMenu::item:selected {background:#ddf4ef;color:#006b5f;}
QMenu::separator {background:#e2eaec;height:1px;margin:4px;}
QScrollBar:vertical {border:none;background:transparent;width:6px;}
QScrollBar::handle:vertical {background:#bdd0d1;border-radius:3px;min-height:32px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0px;}
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {background:transparent;}
QSlider::groove:horizontal {height:5px;border-radius:2px;background:#dce6e9;}
QSlider::sub-page:horizontal {background:#009789; border-radius:2px;}
QSlider::handle:horizontal {background:white; border:3px solid #008677; margin:-5px 0; width:9px; border-radius:7px;}
QDialog {background:#f8fafa;}
QComboBox,QSpinBox {background:white; border:1px solid #ccdadc; border-radius:5px; padding:5px; min-width:160px;}
QDialog QPushButton {padding:6px 15px;}
QToolTip {background:#143238;color:white;border:none;padding:6px;}
"""


def label(name, value=""):
    v = W.QLabel(value)
    v.setObjectName(name)
    v.setTextFormat(Qt.PlainText)
    return v


def row(parent, gap=8):
    layout = W.QHBoxLayout()
    layout.setContentsMargins(0,0,0,0)
    layout.setSpacing(gap)
    parent.addLayout(layout)
    return layout


class Scrub(W.QSlider):
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.setSliderDown(True)
            self.mouseMoveEvent(event)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            span = max(1,self.width()-14)
            self.setSliderPosition(W.QStyle.sliderValueFromPosition(0,self.maximum(),event.x()-7,span))

    def mouseReleaseEvent(self, event):
        self.setSliderDown(False)


class Desktop(W.QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.setWindowTitle("Go1 行走仿真")
        self.setWindowIcon(icon("go1", TEAL))
        self.setMinimumSize(940,580)
        screen = W.QApplication.primaryScreen().availableGeometry()
        self.resize(min(1360,int(screen.width()*.91)),min(862,int(screen.height()*.90)))
        self.setStyleSheet(STYLE)
        self.run = self.cam = None
        self.args = args
        self.paused = False
        self.finished = ""
        self.speed = 1.
        self.seed = args.seed
        self.surface = args.surface or "mixed"
        self.stress = args.stress and args.case in FIELD
        self.decor = True
        self.steps = 0
        self.frames = []
        self.index = -1
        self.detail = ""
        self.ui()
        self.timer = C.QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.setInterval(8)
        self.timer.timeout.connect(self.tick)
        self.start(args)

    def ui(self):
        host = W.QWidget()
        host.setObjectName("main")
        self.setCentralWidget(host)
        layout = W.QHBoxLayout(host)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(0)
        self.sidebar = W.QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(204)
        layout.addWidget(self.sidebar)
        side = W.QVBoxLayout(self.sidebar)
        side.setContentsMargins(9,14,9,10)
        side.setSpacing(5)
        head = row(side,7)
        logo = W.QLabel()
        logo.setPixmap(icon("go1",TEAL).pixmap(31,31))
        head.addSpacing(10)
        head.addWidget(logo)
        head.addWidget(label("brand","Go1 行走仿真"))
        head.addStretch()
        self.list = Scenes()
        self.list.chosen.connect(self.choose)
        side.addWidget(self.list,1)
        main = W.QVBoxLayout()
        layout.addLayout(main,1)
        main.setContentsMargins(22,18,22,16)
        main.setSpacing(13)
        top = row(main,9)
        headings = W.QVBoxLayout()
        headings.setSpacing(5)
        top.addLayout(headings,1)
        title = row(headings,11)
        self.title = label("title")
        self.badge = label("badge")
        title.addWidget(self.title)
        title.addWidget(self.badge,0,Qt.AlignVCenter)
        title.addStretch()
        self.hint = label("hint")
        self.hint.setWordWrap(True)
        headings.addWidget(self.hint)
        self.options = button("tune"," 设置","场景参数、辅助标记和数据显示",self.settings)
        self.expand = button("expand","","全屏 / 退出全屏  F11",self.fullscreen)
        top.addWidget(self.options)
        top.addWidget(self.expand)
        self.viewport = Viewport()
        self.viewport.failed.connect(self.fail)
        self.viewport.resetRequested.connect(lambda: self.camera_select(self.cam.index if self.cam else 0))
        main.addWidget(self.viewport,1)
        console = W.QFrame()
        console.setObjectName("card")
        main.addWidget(console)
        controls = W.QVBoxLayout(console)
        controls.setContentsMargins(15,10,15,13)
        controls.setSpacing(8)
        seek = row(controls,12)
        self.clock = label("clock","00:00.0")
        self.clock.setMinimumWidth(61)
        self.bar = Scrub(Qt.Horizontal)
        self.bar.setFocusPolicy(Qt.NoFocus)
        self.bar.setCursor(Qt.PointingHandCursor)
        self.bar.setMinimumHeight(20)
        self.bar.setToolTip("拖动回看已经生成的轨迹，松开后可继续播放")
        self.bar.sliderPressed.connect(lambda:self.pause(True))
        self.bar.sliderMoved.connect(self.seek)
        self.extent = label("note")
        seek.addWidget(self.clock)
        seek.addWidget(self.bar,1)
        seek.addWidget(self.extent)
        tools = row(controls)
        self.play = button("pause"," 暂停","播放 / 暂停  P",self.toggle,primary=True)
        self.play.setFixedWidth(105)
        self.restart = button("reset"," 重来","从同一初始条件重新开始  R",self.reset)
        self.step = button("next","","暂停并前进一帧  →",self.single)
        self.speed_button = button("speed"," 1×","播放速度",self.speed_menu)
        self.view_button = button("camera"," 跟随视角","机位  C",self.view_menu)
        self.view_button.setMinimumWidth(117)
        self.detail_btn = button("eye"," 错误详情","查看异常详情",self.error_details)
        self.detail_btn.hide()
        for widget in (self.play,self.restart,self.step):
            tools.addWidget(widget)
        tools.addStretch()
        tools.addWidget(self.detail_btn)
        tools.addWidget(self.speed_button)
        tools.addWidget(self.view_button)
        tail = row(main)
        self.tips = label("note","拖动旋转  ·  滚轮缩放  ·  双击复位视角  ·  P 暂停  ·  R 重来")
        self.meta = label("note")
        tail.addWidget(self.tips)
        tail.addStretch()
        tail.addWidget(self.meta)

    def choose(self, number):
        if self.args.scene.number == number and not self.detail:
            return
        s = BY_ID[number]
        stress = self.stress if s.case in FIELD else False
        self.start(scene_args(s,self.seed,stress=stress,surface=self.surface))

    def shutdown(self):
        self.timer.stop()
        self.viewport.clear()
        if self.run:
            self.run.close()
            self.run = None
        if self.cam:
            self.cam.close()
            self.cam = None
        self.frames.clear()

    def start(self, args):
        self.shutdown()
        self.args = args
        s = args.scene
        self.list.select(s.number)
        self.title.setText(s.title)
        self.badge.setText(s.mode)
        self.badge.setProperty("experimental", s.number>=16 or s.number==15)
        self.badge.style().unpolish(self.badge)
        self.badge.style().polish(self.badge)
        self.hint.setText(s.hint)
        self.detail = self.finished = ""
        self.detail_btn.hide()
        self.index = -1
        self.steps = 0
        self.paused = False
        self.bar.setRange(0,0)
        self.bar.setEnabled(False)
        self.clock.setText("00:00.0")
        self.extent.setText("载入中")
        self.meta.setText(self.caption())
        self.play.setText(" 暂停")
        self.play.setIcon(icon("pause","#ffffff"))
        self.view_button.setText(" 双机全景" if s.case=="passage" else " 跟随视角")
        self.speed = 1.
        self.speed_button.setText(" 1×")
        self.enable_controls(False)
        self.run = Run(args)
        self.sync_clock()
        self.timer.start()

    def caption(self):
        a = self.args
        if a.case == "passage":
            return "9 cm 三级台阶  ·  50 Hz 录制轨迹"
        tags = [f"种子 {a.seed}"]
        if a.case == "survey":
            tags.insert(0,SURFACES[a.surface])
        if a.case in FIELD:
            tags.insert(0,POLICIES[a.field_policy])
        if a.stress:
            tags.insert(0,"加压")
        if a.transfer:
            tags.insert(0,"迁移测试")
        return "  ·  ".join(tags)

    def enable_controls(self, enabled):
        for b in (self.play,self.step,self.speed_button,self.view_button):
            b.setEnabled(enabled)

    def sync_clock(self):
        self.last = time.perf_counter()
        self.credit = 0.

    def reset(self):
        if self.cam and self.cam.ready.replay:
            self.finished = self.viewport.ending = ""
            self.seek(0)
            self.pause(False)
        else:
            self.start(self.args)

    def fail(self, message, detail=""):
        self.shutdown()
        self.detail = detail or message
        self.viewport.message = "场景未能载入\n\n"+message[:200]+"\n\n可换一个场景，或点击下方的「错误详情」。"
        self.extent.setText("已停止")
        self.detail_btn.show()
        self.bar.setEnabled(False)
        self.enable_controls(False)
        self.viewport.update()

    def error_details(self):
        box = W.QMessageBox(W.QMessageBox.Warning,"Go1 仿真","请核对模型文件、依赖和显卡驱动。",parent=self)
        box.setDetailedText(self.detail)
        box.exec_()

    def pause(self, value):
        self.paused = self.viewport.paused = bool(value)
        self.steps = 0
        self.play.setText(" 再播放" if self.viewport.ending else " 继续" if value else " 暂停")
        self.play.setIcon(icon("play" if value else "pause","#ffffff"))
        self.sync_clock()
        self.viewport.update()

    def toggle(self):
        if not self.play.isEnabled():
            return
        if self.viewport.ending:
            if self.args.case in MANUAL:
                self.reset()
                return
            self.seek(0)
            self.pause(False)
        else:
            self.pause(not self.paused)

    def single(self):
        if self.step.isEnabled() and not self.viewport.ending:
            self.pause(True)
            self.steps = 1

    def seek(self, index):
        if not self.cam or self.args.case in MANUAL:
            return
        self.pause(True)
        self.index = max(0,min(index,self.count()-1))
        self.viewport.ending = self.finished if self.index==self.count()-1 else ""
        self.cam.last_t = None
        self.present()
        self.pause(True)

    def count(self):
        return self.cam.ready.replay[-1] if self.cam.ready.replay else len(self.frames)

    def present(self):
        if self.index < 0 or not self.cam:
            return
        replay = self.cam.ready.replay
        f = replay_frame(replay,self.index) if replay else self.frames[self.index]
        self.cam.update(f)
        self.clock.setText(duration(f.t))
        if self.args.case in MANUAL:
            self.extent.setText("实时控制")
        else:
            self.bar.setRange(0,self.count()-1)
            self.bar.setValue(self.index)
            self.bar.setEnabled(self.count()>1)
            limit = replay[-1]*replay[2] if replay else self.frames[-1].t
            self.extent.setText(("总时长  " if replay or self.finished else "已模拟  ")+duration(limit))
        self.viewport.refresh()

    def tick(self):
        try:
            self.advance()
        except Exception as exc:
            import traceback
            self.fail(str(exc),traceback.format_exc())

    def advance(self):
        if not self.run:
            return
        if self.cam is None:
            try:
                obj = self.run.queue.get_nowait()
            except Empty:
                return
            if isinstance(obj,Finish):
                self.fail(obj.message,obj.error)
                return
            if not isinstance(obj,Ready):
                raise RuntimeError("首帧缺少场景模型")
            self.cam = self.viewport.camera = Camera(obj)
            self.cam.opt.geomgroup[4] = int(self.decor)
            self.enable_controls(True)
            self.sync_clock()
            self.steps = 1
        if self.paused and not self.steps:
            return
        now = time.perf_counter()
        self.credit = min(.2,self.credit+(now-self.last)*self.speed)
        self.last = now
        dt = self.cam.ready.replay[2] if self.cam.ready.replay else .02
        n = self.steps or int(self.credit/dt)
        if not n:
            return
        consumed = 0
        for _ in range(n):
            if self.index+1 < self.count():
                self.index += 1
            elif self.cam.ready.replay or self.finished:
                self.viewport.ending = self.finished or "回放结束"
                self.pause(True)
                break
            else:
                try:
                    item = self.run.queue.get_nowait()
                except Empty:
                    break
                if isinstance(item,Finish):
                    if item.error:
                        self.fail(item.message,item.error)
                        return
                    self.finished = self.viewport.ending = item.message
                    self.pause(True)
                    self.extent.setText("总时长  "+duration(self.frames[-1].t) if self.frames else "结束")
                    break
                if self.args.case in MANUAL:
                    self.frames[:] = [item]
                    self.index = 0
                else:
                    self.frames.append(item)
                    self.index += 1
            consumed += 1
        if consumed:
            self.credit = max(0.,self.credit-consumed*dt)
            self.steps = 0
            first = self.cam.frame is None
            self.present()
            if first:
                self.sync_clock()

    def popup(self, button_, labels, selected, callback):
        m = W.QMenu(self)
        items = []
        for i, name in enumerate(labels):
            a = m.addAction(name)
            a.setCheckable(True)
            a.setChecked(i == selected)
            items.append(a)
        chosen = m.exec_(button_.mapToGlobal(C.QPoint(0,-m.sizeHint().height()-5)))
        if chosen:
            callback(items.index(chosen))
        m.deleteLater()

    def speed_menu(self):
        opts = (.25,.5,1.,1.5,2.,4.)
        def apply(i):
            self.speed = opts[i]
            self.speed_button.setText(f" {self.speed:g}×")
            self.sync_clock()
        self.popup(self.speed_button,[f"{x:g}×" for x in opts],opts.index(self.speed),apply)

    def camera_select(self, i):
        if self.cam:
            self.cam.preset(i)
            self.view_button.setText(" "+(PAIR_VIEWS if self.cam.ready.replay else VIEWS)[i])
            if self.cam.frame:
                self.cam.update(self.cam.frame)
                self.viewport.refresh()

    def view_menu(self):
        if self.cam:
            self.popup(self.view_button, PAIR_VIEWS if self.cam.ready.replay else VIEWS,
                       self.cam.index,self.camera_select)

    def fullscreen(self):
        full = not self.isFullScreen()
        self.sidebar.setVisible(not full)
        self.expand.setIcon(icon("shrink" if full else "expand"))
        if full:
            self.showFullScreen()
        else:
            self.showNormal()

    def settings(self):
        import copy
        was_paused = self.paused
        self.pause(True)
        a = copy.copy(self.args)
        dlg = W.QDialog(self)
        dlg.setWindowTitle("场景设置")
        form = W.QFormLayout(dlg)
        form.setSpacing(14)
        form.setContentsMargins(22,22,22,20)
        seed = W.QSpinBox()
        seed.setRange(0,2147483647)
        seed.setValue(a.seed)
        if a.case!="passage" and not a.transfer:
            form.addRow("场景种子",seed)
        surface = W.QComboBox()
        surface.addItems(SURFACES.values())
        surface.setCurrentIndex(list(SURFACES).index(self.surface))
        if a.case == "survey":
            form.addRow("地面类型",surface)
        if a.case in FIELD:
            choices=policy_options(a.scene)
            policy=W.QComboBox()
            for name in choices:policy.addItem(POLICIES[name],name)
            policy.setCurrentIndex(choices.index(a.field_policy))
            if len(choices)>1:form.addRow("行走策略",policy)
        stress = W.QCheckBox("加大起伏和载荷，降低摩擦" if a.case in FIELD else "使用扰动测试")
        stress.setChecked(a.stress)
        if not a.transfer and a.case in (*FIELD,*SKILLS,"threshold","curb","ramp","pedestrian","edge","depth_loss"):
            form.addRow("难度",stress)
        telemetry = W.QCheckBox("显示状态和实时数据")
        telemetry.setChecked(self.viewport.telemetry)
        form.addRow("画面",telemetry)
        extras = W.QCheckBox("显示辅助标记和环境布景")
        extras.setChecked(self.decor)
        form.addRow("",extras)
        form.addRow(label("note","变更种子、地面或难度会重新开始本次仿真。"))
        actions = W.QDialogButtonBox(W.QDialogButtonBox.Ok|W.QDialogButtonBox.Cancel)
        actions.button(W.QDialogButtonBox.Ok).setText("确定")
        actions.button(W.QDialogButtonBox.Cancel).setText("取消")
        actions.accepted.connect(dlg.accept)
        actions.rejected.connect(dlg.reject)
        form.addRow(actions)
        if dlg.exec_():
            self.viewport.telemetry = telemetry.isChecked()
            self.decor = extras.isChecked()
            a.stress, a.seed = stress.isChecked(), seed.value()
            if a.case == "survey":
                a.surface = list(SURFACES)[surface.currentIndex()]
                self.surface = a.surface
            self.seed = a.seed
            if a.case in FIELD:
                a.field_policy=policy.currentData()
                self.stress = a.stress
            if a != self.args:
                self.start(a)
                return
            if self.cam:
                self.cam.opt.geomgroup[4] = int(self.decor)
                self.viewport.refresh()
        self.pause(was_paused)

    def keyPressEvent(self,e):
        k = e.key()
        if k in (Qt.Key_F11,Qt.Key_Escape):
            if k==Qt.Key_F11 or self.isFullScreen():
                self.fullscreen()
        elif k == Qt.Key_R and not e.isAutoRepeat():
            self.reset()
        elif k == Qt.Key_C and self.cam:
            self.camera_select((self.cam.index+1)%4)
        elif k == Qt.Key_Right:
            self.single()
        elif k == Qt.Key_Left and self.index>0:
            self.seek(self.index-1)
        elif k == Qt.Key_P or (k == Qt.Key_Space and self.args.case not in MANUAL):
            if not e.isAutoRepeat():
                self.toggle()
        elif self.args.case in MANUAL and self.run:
            self.command(k)
        else:
            super().keyPressEvent(e)

    def command(self, k):
        vx,vy,wz = self.run.command
        multi = self.args.case == "motion"
        if k in (Qt.Key_W, Qt.Key_S):
            vx = max(-.28 if multi else 0.,min(.40 if multi else .24,vx+(.04 if k==Qt.Key_W else -.04)))
        elif multi and k in (Qt.Key_Q, Qt.Key_E):
            vy = max(-.20,min(.20,vy+(.04 if k==Qt.Key_Q else -.04)))
        elif k in (Qt.Key_A, Qt.Key_D):
            wz = max(-.8,min(.8,wz+(.15 if k==Qt.Key_A else -.15)))
        elif k == Qt.Key_Space:
            vx = vy = wz = 0.
        self.run.command = tuple(round(v,4) for v in (vx,vy,wz))

    def changeEvent(self,e):
        if e.type()==C.QEvent.ActivationChange and not self.isActiveWindow():
            if getattr(self,"run",None) and self.args.case in MANUAL:
                self.run.command = (0.,0.,0.)
        super().changeEvent(e)

    def closeEvent(self,e):
        self.shutdown()
        super().closeEvent(e)


def show(args):
    W.QApplication.setAttribute(Qt.AA_EnableHighDpiScaling,True)
    W.QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps,True)
    G.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = W.QApplication([sys.argv[0]])
    app.setApplicationName("Go1 行走仿真")
    app.setFont(font(14))
    window = Desktop(args)
    window.show()
    return app.exec_()
