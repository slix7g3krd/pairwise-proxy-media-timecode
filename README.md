# pairwise-proxy-media-timecode

## 领域

游戏、图形与多媒体

## 主题

代理媒体剪辑的源时间码与帧率映射

## 说明

源时间码映射、代理就绪屏障、色彩空间统一。

初始状态下 `av/proxymedia.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
