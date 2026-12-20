# 研究数据与重建方法

NY、FL、TX 分州建模，观测周为 2019 年 1 月 7 日至 13 日。给定起点向州内其他普查区的估计流出总量，预测各目的地分得的份额。候选资格由独立地理名册确定。**只有起点按空间块划分，目的地始终覆盖全州其余合格普查区。**

| 划分 | 州内网格数之和 | 起点 | 正流出起点 | 有向候选 | 发布正值 | 发布零值 | 未发布 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 训练 | 823 | 10,095 | 10,013 | 48,692,809 | 1,369,870 | 1,888 | 47,321,051 |
| 验证 | 118 | 1,371 | 1,369 | 6,604,963 | 175,320 | 66 | 6,429,577 |
| 测试 | 232 | 2,886 | 2,863 | 13,923,486 | 390,584 | 297 | 13,532,605 |
| 合计 | 1,173 | 14,352 | 14,245 | 69,221,258 | 1,935,774 | 2,251 | 67,283,233 |

[州级数据表](../tables/table1.csv) · [逐州分组统计](split.csv) · [完整网格分配](cells.csv) · [分片清单](geods.csv) · [文件摘要](fingerprints.json)

## 可以复现到哪一步

| 可用材料 | 可做的核验 |
|---|---|
| 仅本目录 | 从网格计数重建分配，复算候选规模与覆盖率，校验 20 片清单的行数、字节数和汇总表摘要 |
| GeoDS 原始周表、TIGER/Line 地理属性 | 重建名册、起点划分、流量和观测状态。可核验九份预处理文件中的八份 |
| 上述输入加授权的历史特征表，或六份同版本道路与设施分表和人口表 | 重建完整模型输入，按文件核对字节级 SHA-256 |
| 现成的九份预处理文件 | 可直接检查版本，再接入[模型数据接口](../src/models/data.py) |

原始周表、逐路线记录、逐起点总量和历史地理分表均不随仓库分发。**完整预测复现的额外条件是取得与论文一致的历史特征**。公开 OSM 原图不能保证重建出相同的分类、边界裁切与汇总结果。本文不把使用新快照、替代特征或合成输入的运行计作论文复现。

## 运行

以下命令从项目根目录执行，仅需 Python 3.9 以上标准库。先运行无原始数据的检查。为下载和中间结果选择仓库外的新目录，在下例中 shell 变量 `D` 指向该目录。完整重扫建议至少预留 3 GB 可用内存和 2 GB 空间，另计本地地理档案。

```sh
python3 -B data/check.py
D="$(mktemp -d)"
printf '%s\n' "$D"
```

### 1. 取得观测周与地理名册

[GeoDS 固定周目录](https://github.com/GeoDS/COVID19USFlows-WeeklyFlows-Ct2019/tree/a9f91700a1298c5ff8d0553e15327cc5b3ad8baa/weekly_flows/ct2ct/2019_01_07)对应 [Kang 等的数据论文](https://doi.org/10.1038/s41597-020-00734-5)。[字段说明与使用条款](https://github.com/GeoDS/COVID19USFlows-WeeklyFlows-Ct2019/blob/a9f91700a1298c5ff8d0553e15327cc5b3ad8baa/README.md)说明 `pop_flows` 是从访问观测推算的流量。不能视为去重人数或完整的真实出行记录。下载命令只访问该周固定版本的 20 个原始文件。已有文件先验摘要，不合格时停止。

```sh
python3 -B data/geods.py "$D/week" --download
mkdir -p "$D/tiger"
for code in 12 36 48; do
  file="tl_2019_${code}_tract.zip"
  curl -fL --retry 2 "https://www2.census.gov/geo/tiger/TIGER2019/TRACT/$file" -o "$D/tiger/$file"
done
G="$D/tiger"
```

手工下载时，周表允许官方文件名 `weekly_ct2ct_2019_01_07_0.csv` 至 `…_19.csv`，也允许改名为 `0.csv` 至 `19.csv`。可保留 gzip 压缩并追加 `.gz`。验证使用解压后的原始字节，不能重写 CSV。地理文件取自 [2019 TIGER/Line 普查区目录](https://www2.census.gov/geo/tiger/TIGER2019/TRACT/)，程序直接读取三个 ZIP 内的同名 DBF，也可在同一目录放解压后的 DBF。若无法取得 ZIP，可把 `G` 改为授权历史名册 CSV 文件名，列要求见下文。只接受规范化后与冻结地理属性一致的版本。

可选的中间输出会保存三份州内异区表，方便重复核验时跳过全国扫描。输出目录须尚不存在。后面的构建命令中将 `--week "$D/week"` 换成 `--states "$D/states"` 即可复用。

```sh
python3 -B data/geods.py "$D/week" --extract "$D/states"
```

### 2. 无历史特征时重建地理和观测

```sh
python3 -B data/prepare.py build --week "$D/week" --geography "$G" --out "$D/geography-and-labels"
```

输出明确标记八份文件通过，缺少 `features.csv`。该分支不补零或伪造缺失特征。有特征的读者可跳过这一步。

### 3. 取得历史特征

如果已获准使用相同的 `features.csv`，将其放到 `$D/features.csv` 后跳到第 4 步。否则需向原始资料持有方获取地理汇总分表。按资料随附说明，这些表来自 Geofabrik 2019-01-01 快照，© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)，参见 [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)。现有记录未覆盖从 PBF 到分表的全部提取细节，也未找到可保证同版本的公开分表下载地址。六份输入的 SHA-256 列在 [input](fingerprints.json) 下，可在使用前判断版本。其他来源的数据许可分别依各发布方规定。

将三州各自的 `FL_road.csv`、`FL_facility.csv` 及相应 NY、TX 文件放在 `$D/osm` 内，允许子目录，每个文件名只出现一次。以下命令只查询 [2010 人口普查数据镜像](https://services2.arcgis.com/FiaPA4ga0iQKduv3/arcgis/rest/services/US_Census_Households/FeatureServer/2) 的 `GEOID10,TOTPOP10`，采用州代码 12、36、48，按 GEOID10 分页读取。若在线版本改变或服务不可用，改用 `--population "$D/population.csv"` 代替 `--fetch-population`，输入须为校正前的匹配版本。

```sh
python3 -B data/features.py --geography "$G" --osm "$D/osm" \
  --fetch-population --out "$D/features.csv"
```

人口为 2010 年的历史代理。按 [Census 地理变更记录](https://www.census.gov/programs-surveys/acs/technical-documentation/table-and-geography-changes/2011/geography-changes.html)和[技术勘误](https://www2.census.gov/census_2010/08-SF1_Congressional_Districts_116/0CD116_TechnicalDocumentation.pdf#page=267)，对纽约州 Madison 与 Oneida 的 12 个区号作对应转换，并将 Oneida 的 41 人从 230 区调整至 249 区。校正保持总人口不变。零人口区保留在候选中。道路与设施的表内零值只能说明该分表未计入相应数量，无法据此区分真实不存在和地图覆盖不足。

### 4. 预处理与一致性检验

```sh
python3 -B data/prepare.py build --week "$D/week" --geography "$G" \
  --features "$D/features.csv" --out "$D/model-data"
python3 -B data/prepare.py verify "$D/model-data"
```

已有完整数据时可直接将 `verify` 后的目录换成自己的数据目录。九份文件全部匹配时显示 `9/9`。输出目录包含下列九份 CSV，以及用于对照本目录的 `evidence/cells.csv` 和 `evidence/split.csv`。新构建仅在核验成功后写入最终目录，不覆盖旧结果。除核对数据来源和完整性外，程序不使用任何模型表现选择样本。

## 数据字典

所有标识符均以文本读取。通用格式为 UTF-8、逗号分隔、单行列名、LF 换行。GEOID 为 11 位普查区代码，保留前导零。州顺序按 FL、NY、TX，各州内按 GEOID 升序。每份标签表按起点再按目的地升序。

| 模型输入 | 字段和含义 |
|---|---|
| `destinations.csv` | `id,state,lat,lon`。三州全部 14,352 个有陆地区。经纬度为十进制度内部代表点 |
| `features.csv` | `id,pop,poi,road`。历史常住人口代理、五类设施点总数、三类道路总长度（米）。保留全 14,428 个原地理键，76 个纯水域区人口留空。模型只按有陆地名册连接 |
| `roster.csv` | 仅供核查，模型读取其余八份文件。`id,state,lat,lon,block,split,total`。独立地理名册附起点分组与给定总量。禁止把其他起点的总量用作目的地特征 |
| `{train,val,test}_origins.csv` | 每份为 `id,total`，含所选起点的州内异区流出估计量之和，保留零值 |
| `{train,val,test}.csv` | 每份为 `origin,destination,pop_flows`。仅存发布行，含显式零。候选键缺行表示未发布，评价时其观测值按零处理。标签不进入预测特征或候选过滤 |

| 外部输入 | 最低内容与约束 |
|---|---|
| GeoDS 周表 | `geoid_o,geoid_d,lng_o,lat_o,lng_d,lat_d,date_range,visitor_flows,pop_flows`。检查周次和键，仅取 `pop_flows` 作标签。本周所有值均可无损转为非负整数。流量表坐标不用于定资格 |
| TIGER/Line | `GEOID,ALAND,AWATER,INTPTLAT,INTPTLON`。历史 CSV 对应列 `GEOID,land_m2,water_m2,lat,lon`。面积单位平方米。只用 ALAND 大于零的区。内部代表点不一定为几何形心 |
| `population.csv` | `id,pop`。14,352 条校正前的 GEOID10 和 TOTPOP10，按代码升序。校正后的中间表摘要另列 |
| `*_facility.csv` | `GEOID,class,kind,n`。每区五类 education、food、health、retail、transport，各有 place_point 与 building。只求和 place_point |
| `*_road.csv` | `GEOID,main_m,residential_m,other_m`。用精确浮点求和函数 `math.fsum` 合计，不重复加入边界统计。土地用途面积与建筑物数均未进入正式模型 |

## 划分与核验依据

1. [分片扫描](geods.py)以解压长度、Git 对象标识和 SHA-256 校验 20 片，共 1,097,653,853 字节、8,681,802 个唯一有向键。整周 73,539 个起点中有 19 个分布在多片，须跨片合并后再算完整总量。筛到三州内异区有 1,938,102 个发布键，排除 77 个涉及纯水域的发布零值。各州中间摘要只对排序后的数据行计算，排除表头与压缩元数据。
2. [地理筛选与空间划分](prepare.py)按州对 `GEOID,ALAND,AWATER,INTPTLAT,INTPTLON` 排序，坐标保持七位小数，按无表头、LF 结尾记录核验。2019 年版地理资料晚于观测周，适用于事后估计。[NHGIS 地理镜像](https://www.arcgis.com/home/item.html?id=78db9926b4864fcea98ef3689ccd280b)与三州全部有陆地区的键、面积和内部点一致。佛州仍有 38 个排除的纯水域键未获独立逐项确认。正式构建使用已核验的历史属性表，未证明镜像与 Census 原始 ZIP 在文件层面相同。
3. 将 NAD83 内部点投影到 EPSG:5070，以两轴坐标除以 25,000 后分别向下取整，网格键为州和 `x_y`。按州、按网格内区数分五层（1、2–3、4–7、8–15、16 以上），五个事先检查过的得州网格固定训练。每州以种子 20261220 在各层整块打乱 600 次，以区数比例对 70%、10%、20% 的平方偏差和最小选择划分。未按人口联合分层。程序核对 1,173 个州内网格的分配与数量。
4. `split.csv` 中 `blocks,origins,share,positive_origins` 分别表示网格数、起点数、州内起点占比及正流出起点数。`pairs,positive,explicit_zero,unpublished,flow` 分别表示全候选数、正值键、发布零值键、未发布键和估计流量合计。任一分组的候选规模为该组起点数乘以州内合格区数减一。模型质量评价只使用正流出起点，完整分组的规模统计保留零流出起点。
5. 完整重建实测使用原始 20 片、已核验地理 CSV、人口镜像存档及六份历史道路和设施分表。生成的九份 CSV 逐字节匹配，另核对两个分组文件。纽约和得州 DBF 解析与人口分页记录也已离线核对。未重新在线下载全套资料，未验证三个官方 ZIP 的全流程下载。
