# 论文全文与排版

[双栏 PDF](main.pdf) · [可编辑 Word](paper.docx) · [LaTeX 主文件](main.tex) · [图表标题与注释](captions.json)

论文为 A4 双栏全文。PDF 用于核对版面，Word 中可以编辑公式和表格。Word 独立分页，替换字体或图片后应检查公式、题注与分页。

## 在副本中重建 PDF

保持 `paper/`、`figures/` 和 `tables/` 为同级目录。从仓库根目录运行以下命令。

```bash
cd paper
python captions.py
tectonic main.tex
```

[captions.py](captions.py) 将标题和注释写入 [inserts.tex](inserts.tex)。只编译现有版本时可直接运行最后一条命令。排版依赖 IEEEtran、xeCJK、fontspec、booktabs 及相关宏包，Tectonic 首次使用通常需要网络。原版使用 Songti SC、Songti SC Bold 和 Times New Roman。若改用本机字体，请同步检查主文件和[表格样式](../tables/style.tex)。本版在原字体环境下重编译得到 9 页，逐页渲染与随附 PDF 一致。

如需替换插图，按[制图指南](../figures/README.md)在单独目录生成 PDF，再修改排版副本中的图件路径。独立表格 PDF 便于引用，论文正文使用可编辑的三线表片段。重新编译不会同步改动 Word。
