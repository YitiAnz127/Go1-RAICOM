"""Controls and 3D viewport for the Go1 desktop app."""
import math

from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W
from PyQt5.QtCore import Qt
from PyQt5.QtSvg import QSvgRenderer

from src.viewer.catalog import SCENES

INK = "#18323a"
MUTED = "#657b83"
TEAL = "#007d70"
PATHS = {
    "play": "M7 4 L20 12 7 20 Z",
    "pause": "M8 5 V19 M16 5 V19",
    "next": "M6 5 L16 12 6 19 Z M19 5 V19",
    "reset": "M4 10 a8 8 0 1 1 1 7 M4 4 V10 H10",
    "camera": "M3 7 H7 L9 4 H15 L17 7 H21 V20 H3 Z M16 13 a4 4 0 1 1 -8 0 a4 4 0 1 1 8 0",
    "speed": "M4 18 A9 9 0 1 1 20 18 H4 Z M12 14 L17 9 M12 6 V7 M5 11 L6 12",
    "expand": "M9 4 H4 V9 M15 4 H20 V9 M9 20 H4 V15 M15 20 H20 V15",
    "shrink": "M4 9 H9 V4 M15 4 V9 H20 M4 15 H9 V20 M20 15 H15 V20",
    "eye": "M2 12 Q12 -3 22 12 Q12 27 2 12 Z M15 12 a3 3 0 1 1 -6 0 a3 3 0 1 1 6 0",
    "tune": "M4 7 H10 M14 7 H20 M10 5 H14 V9 H10 Z M4 17 H6 M10 17 H20 M6 15 H10 V19 H6 Z",
    "folder": "M3 19 V5 H10 L13 8 H21 V19 Z M3 11 H21",
    "panel": "M3 4 H21 V20 H3 Z M9 4 V20 M5.5 8 H6.5 M5.5 12 H6.5",
    "go1": "M3 8 L6 6 H15 L18 4 H21 V8 H18 L16 11 H6 Z M5 10 L8 14 6 20 M14 11 L17 15 15 20 M10 13 L11 18 M19 11 L21 17",
    "chevron": "M7 9 L12 14 L17 9",
}


def icon(name, color=INK):
    stroke = 3.3 if name == "pause" else 1.85
    fill = color if name == "play" else "none"
    svg = f'<svg width="24" height="24" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path d="{PATHS[name]}" stroke="{color}" stroke-width="{stroke}" stroke-linejoin="round" stroke-linecap="round" fill="{fill}"/></svg>'
    pix = G.QPixmap(72,72)
    pix.fill(Qt.transparent)
    p = G.QPainter(pix)
    QSvgRenderer(svg.encode()).render(p)
    p.end()
    return G.QIcon(pix)


def font(px, bold=False, numeric=False):
    f = G.QFont("Segoe UI" if numeric else "Microsoft YaHei UI")
    f.setPixelSize(px)
    f.setWeight(G.QFont.DemiBold if bold else G.QFont.Normal)
    return f


def button(symbol, title, tip, slot, *, primary=False):
    b = W.QPushButton(icon(symbol, "#ffffff" if primary else INK), title)
    b.setObjectName("primary" if primary else "control")
    b.setIconSize(C.QSize(18,18))
    b.setToolTip(tip)
    b.setCursor(Qt.PointingHandCursor)
    b.setFocusPolicy(Qt.NoFocus)
    b.setFixedHeight(37)
    if not title:
        b.setFixedWidth(38)
    b.clicked.connect(slot)
    return b


class RowDelegate(W.QStyledItemDelegate):
    def paint(self, p, opt, index):
        p.save()
        p.setRenderHint(G.QPainter.Antialiasing)
        r = opt.rect
        num = index.data(Qt.UserRole)
        if num is None:
            p.setPen(G.QColor("#74868a"))
            p.setFont(font(12, True))
            p.drawText(r.adjusted(15,5,0,0), Qt.AlignVCenter, index.data())
        else:
            selected = bool(opt.state & W.QStyle.State_Selected)
            if selected or opt.state & W.QStyle.State_MouseOver:
                p.setPen(Qt.NoPen)
                p.setBrush(G.QColor("#d8f1eb" if selected else "#edf3f3"))
                p.drawRoundedRect(r.adjusted(4,1,-4,-1),7,7)
            p.setPen(G.QColor(TEAL if selected else "#85979d"))
            p.setFont(font(12, True, True))
            p.drawText(r.adjusted(16,0,0,0), Qt.AlignVCenter, f"{num:02}")
            p.setPen(G.QColor("#006c60" if selected else INK))
            p.setFont(font(14,selected))
            p.drawText(r.adjusted(45,0,0,0), Qt.AlignVCenter, index.data())
            if selected:
                p.setPen(Qt.NoPen)
                p.setBrush(G.QColor(TEAL))
                p.drawEllipse(r.right()-20, r.center().y()-3, 6,6)
        p.restore()


class Scenes(W.QListWidget):
    chosen = C.pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.setObjectName("scenes")
        self.setItemDelegate(RowDelegate(self))
        self.setFocusPolicy(Qt.NoFocus)
        self.setVerticalScrollMode(W.QAbstractItemView.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.viewport().setCursor(Qt.PointingHandCursor)
        self.rows = {}
        group = None
        for s in SCENES:
            if s.group != group:
                group = s.group
                head = W.QListWidgetItem(group, self)
                head.setFlags(Qt.NoItemFlags)
            row = W.QListWidgetItem(s.title, self)
            row.setData(Qt.UserRole, s.number)
            row.setToolTip(s.hint)
            self.rows[s.number] = row
        self.itemClicked.connect(self._click)
        self.fit(770)

    def _click(self, item):
        n = item.data(Qt.UserRole)
        if n is not None:
            self.chosen.emit(n)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit(self.viewport().height())
        if self.currentItem():
            self.scrollToItem(self.currentItem(), W.QAbstractItemView.EnsureVisible)

    def fit(self, height):
        headers=self.count()-len(SCENES)
        h = min(36,max(28,(height-headers*26-5)//len(SCENES)))
        for i in range(self.count()):
            item = self.item(i)
            size = C.QSize(160,26 if item.data(Qt.UserRole) is None else h)
            if item.sizeHint() != size:
                item.setSizeHint(size)

    def select(self,n):
        self.setCurrentItem(self.rows[n])
        self.scrollToItem(self.rows[n], W.QAbstractItemView.EnsureVisible)


PHASES = {
    "approach":"接近障碍","ascent":"上阶","transfer":"重心转移","turn":"登顶转向",
    "descent":"下阶","settle":"检查站稳","crouch":"预压","thrust":"起跳",
    "airborne":"腾空","landing":"落地缓冲","continue":"落地后行走","stand":"停车",
    "push_left":"受到向左侧推","push_right":"受到向右侧推","recover":"恢复平衡",
    "steady":"恢复行走","field":"地形跟随","edge":"临边停车","depth_loss":"深度中断",
    "moving_crossing":"等待行人通过","brake_for_crossing":"为横穿目标减速","depth_passage":"通道对正",
    "riser_support":"登上路缘","depth_cliff":"检测到落差",
    "search":"林间行走","detour":"绕开障碍","vertical":"障碍前停车","ground_verified":"复核坡面",
    "one_sided":"检查两侧支撑","reacquire":"恢复深度","stale":"等待新观测",
    "maze":"进入挡板区","maze_turn":"绕开挡板","alignment":"台阶前对齐",
    "finish_approach":"准备返程跳障","park":"四足停靠",
    **{f"slalom_{i}":"通过挡板区" for i in range(11)},
    **{f"walk_to_{i}":f"前往第 {i+1} 站" for i in range(4)},
    **{f"station_{i}":f"第 {i+1} 站停车" for i in range(4)},
    "walk":"自主行走", "start":"起步", "manual":"手动控制", "sweep":"蹲起跟随",
    "cadence":"变频踏步", "reach":"跟随转向", "downward_edge":"检测到临边",
    "missing_depth":"深度数据中断", "crossing_person":"行人避让", "rough":"地形跟随",
    "verified_descent":"下坡", "confirmed_grade":"坡面支撑", "level_again":"坡后回正",
    "restore_heading":"调整方向", "finish_cruise":"接近目标", "recover_brace":"恢复支撑",
    "reacquire_clearance":"确认通行空间", "incline_support":"坡面支撑",
    "Slalom":"绕挡板", "Align":"减速对齐", "Stairs":"上下台阶", "Settle":"站稳观察",
    "Stable":"已站稳", "Fall":"失稳结束", "Joint limit":"关节越限", "Incomplete":"未完成",
}


def duration(t):
    tenths = round(t*10)
    return f"{tenths//600:02}:{(tenths//10)%60:02}.{tenths%10}"


class Viewport(W.QWidget):
    resetRequested = C.pyqtSignal()
    failed = C.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(400,260)
        self.setSizePolicy(W.QSizePolicy.Expanding,W.QSizePolicy.Expanding)
        self.setCursor(Qt.OpenHandCursor)
        self.resizeDelay = C.QTimer(self, singleShot=True, interval=180)
        self.resizeDelay.timeout.connect(self.refresh)
        self.press = self.drag = None
        self.telemetry = True
        self.title = ""
        self.clear()

    def clear(self):
        self.camera = None
        self.image = None
        self.message = "正在加载场景…"
        self.paused = False
        self.ending = ""
        self.drag = self.press = None
        self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.resizeDelay.start()

    def refresh(self):
        if not self.camera or not self.camera.frame:
            return
        try:
            w, h = self.width(), self.height()
            factor = min(self.devicePixelRatioF(),1600/max(w,1),1000/max(h,1))
            im = self.camera.draw(max(64,int(w*factor)),max(64,int(h*factor)),
                                  resize=not self.resizeDelay.isActive())
            self.image = G.QImage(im.data, im.shape[1], im.shape[0], im.strides[0],
                                  G.QImage.Format_RGB888).copy()
            self.update()
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.drag = self.press = e.pos()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self,e):
        if self.camera and self.drag is not None:
            v = e.pos()-self.drag
            self.drag = e.pos()
            self.camera.rotate(v.x(),v.y())
            self.refresh()

    def mouseReleaseEvent(self,e):
        self.drag = self.press = None
        self.setCursor(Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self,e):
        self.resetRequested.emit()

    def wheelEvent(self,e):
        if self.camera:
            self.camera.zoom(e.angleDelta().y()/120.)
            self.refresh()

    def paintEvent(self, e):
        p = G.QPainter(self)
        try:
            p.setRenderHint(G.QPainter.Antialiasing)
            clip = G.QPainterPath()
            clip.addRoundedRect(C.QRectF(self.rect()), 12,12)
            p.setClipPath(clip)
            if self.image is None:
                p.fillRect(self.rect(),G.QColor("#e1e9e9"))
                p.setFont(font(15,True))
                p.setPen(G.QColor(INK))
                p.drawText(self.rect().adjusted(40,32,-40,-32),
                           Qt.AlignCenter|Qt.TextWordWrap,self.message)
                return
            p.setRenderHint(G.QPainter.SmoothPixmapTransform)
            p.drawImage(self.rect(), self.image)
            self.draw_overlay(p)
        finally:
            p.end()

    def draw_overlay(self, p):
        cam = self.camera
        frame = cam.frame
        status = self.ending or ("已暂停" if self.paused else "播放中" if cam.ready.replay else "运行中")
        if not self.telemetry and not (self.paused or self.ending):
            return
        color = "#ffd783" if self.paused else "#66edca"
        if self.ending and any(t in self.ending for t in ("失稳","碰撞","超出","未满足")):
            color = "#ffac74"
        p.setFont(font(13, True))
        text = status
        if not cam.ready.replay and not self.ending:
            phase = PHASES.get(frame.action, "地形跟随" if hasattr(cam.ready.scene, "grid") else "自主行走")
            text += "   /   " + phase
        width = G.QFontMetrics(p.font()).horizontalAdvance(text)+42
        p.setPen(Qt.NoPen)
        p.setBrush(G.QColor(15,39,44,207))
        p.drawRoundedRect(16,16,width,33,8,8)
        p.setBrush(G.QColor(color))
        p.drawEllipse(29,29,7,7)
        p.setPen(Qt.white)
        p.drawText(44,16,width-28,33,Qt.AlignVCenter,text)
        if not self.telemetry:
            return
        if cam.ready.replay:
            for j,(tag,clr,title) in enumerate((("A","#ffac75","直接切换"),("B","#6de1d0","先对齐"))):
                phase = PHASES.get(frame.command[j],frame.command[j])
                y = self.height()-54 if j else 61
                p.setPen(Qt.NoPen)
                p.setBrush(G.QColor(15,39,44,215))
                p.drawRoundedRect(16,y,177,34,7,7)
                p.setPen(G.QColor(clr)); p.setFont(font(15,True,True))
                p.drawText(29,y,21,34,Qt.AlignVCenter,tag)
                p.setPen(Qt.white); p.setFont(font(13))
                p.drawText(50,y,143,34,Qt.AlignVCenter,title+"   ·   "+phase)
            return
        q = frame.qpos
        if frame.envelope and self.width()>680:
            rate,effort,margin=frame.envelope
            label=f"关节峰值   速度 {rate:.0%}   力矩 {effort:.0%}    当前角度余量 {math.degrees(margin):.1f}°"
            p.setFont(font(12,True))
            w=G.QFontMetrics(p.font()).horizontalAdvance(label)+26
            x=self.width()-w-16
            yy=16 if x>width+28 else 56
            p.setPen(Qt.NoPen)
            p.setBrush(G.QColor(15,39,44,207))
            p.drawRoundedRect(x,yy,w,33,8,8)
            p.setPen(G.QColor("#ffb379" if max(rate,effort)>.95 or margin<.05 else "#e6f9f7"))
            p.drawText(x+13,yy,w-26,33,Qt.AlignVCenter,label)
        lean = math.degrees(math.acos(max(-1.,min(1.,1.-2.*(q[4]**2+q[5]**2)))))
        metrics = [("速度",f"{frame.speed:.2f} m/s"),("倾角",f"{lean:.1f}°")]
        if cam.ready.goal is not None:
            goal = cam.ready.goal
            if cam.ready.scene.case == "edge":
                metrics.append(("中心距边缘", f"{cam.ready.scene.feature_x-q[0]:.2f} m"))
            else:
                title="距停靠区" if cam.ready.scene.case=="circuit" else "距目标"
                metrics.append((title,f"{math.hypot(goal[0]-q[0],goal[1]-q[1]):.2f} m"))
        elif frame.command:
            vx,vy,wz=frame.command
            metrics.append(("指令  前 / 侧 / 转", f"{vx:+.2f}  {vy:+.2f}  {wz:+.2f}"))
        else:
            metrics.append(("机身高度", f"{q[2]:.2f} m"))
        widths = [105,83,170 if frame.command else 115]
        y = self.height()-76
        p.setBrush(G.QColor(15,39,44,207));p.setPen(Qt.NoPen)
        p.drawRoundedRect(16,y,sum(widths),60,9,9)
        x = 16
        for i,(caption,value) in enumerate(metrics):
            if i:
                p.setPen(G.QColor(245,255,255,53))
                p.drawLine(x,y+13,x,y+47)
            p.setFont(font(12));p.setPen(G.QColor("#c6dcdb"))
            p.drawText(x+14,y+6,widths[i]-14,20,Qt.AlignVCenter,caption)
            p.setFont(font(16, True, True));p.setPen(Qt.white)
            p.drawText(x+14,y+25,widths[i]-14,26,Qt.AlignVCenter,value)
            x += widths[i]
