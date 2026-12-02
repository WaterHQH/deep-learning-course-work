"""Build the editable Chinese course report from measured results."""
import csv
import json
from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
S=json.loads((R/'summary.json').read_text())
E=json.loads((R/'environment.json').read_text())
rows=list(csv.DictReader((R/'metrics.csv').open(encoding='utf-8')))
def mean(n,s=0,k='accuracy'): return S[n][str(s)][k]['mean']
def pct(n,s=0): return f'{mean(n,s)*100:.2f}'
def pm(n,s=0,k='accuracy',scale=100):
    v=S[n][str(s)][k]
    digits=4 if scale==1 else 2
    return f"{v['mean']*scale:.{digits}f} ± {v['std']*scale:.{digits}f}"

d=Document()
sec=d.sections[0]; sec.page_width=Cm(21); sec.page_height=Cm(29.7)
sec.top_margin=Cm(2); sec.bottom_margin=Cm(1.9); sec.left_margin=Cm(2.1); sec.right_margin=Cm(2.1)
for name in ['Normal','Title','Heading 1','Heading 2','Caption']:
    st=d.styles[name]; st.font.name='Times New Roman'; st.font.color.rgb=RGBColor(0,0,0)
    st.element.rPr.rFonts.set(qn('w:eastAsia'),'宋体' if name in ['Normal','Caption'] else '黑体')
st=d.styles['Normal']; st.font.size=Pt(10.5); st.paragraph_format.line_spacing=1.23; st.paragraph_format.space_after=Pt(5)
d.styles['Title'].font.size=Pt(19)
d.styles['Heading 1'].font.size=Pt(14)
d.styles['Heading 2'].font.size=Pt(11.5)
for style in d.styles:
    for border in list(style.element.iter(qn('w:pBdr'))):
        border.getparent().remove(border)
sec.header.paragraphs[0].text='天津大学  深度学习课程设计  |  2026 秋季'
sec.header.paragraphs[0].style=d.styles['Caption']
p=sec.footer.paragraphs[0]; p.alignment=1
fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); p._p.append(fld)
def p(t): d.add_paragraph(t)
def h(t): d.add_heading(t,level=1)
def page(): d.add_page_break()
def table(headers,body):
    t=d.add_table(rows=1,cols=len(headers)); t.style='Table Grid'
    for c,s in zip(t.rows[0].cells,headers): c.text=s
    for row in body:
        for c,s in zip(t.add_row().cells,row): c.text=str(s)
    for i,row in enumerate(t.rows):
        for c in row.cells:
            for para in c.paragraphs:
                para.paragraph_format.space_after=Pt(4); para.paragraph_format.space_before=Pt(4)
                for r in para.runs: r.font.size=Pt(9)
            if i==0:
                shade=OxmlElement('w:shd'); shade.set(qn('w:fill'),'EAEAEA'); c._tc.get_or_add_tcPr().append(shade)
    d.add_paragraph()
def image(name,width,caption):
    d.add_picture(str(R/name),width=Cm(width)); d.add_paragraph(caption,style='Caption')

d.add_heading('小样本手写数字分类方法比较\n及噪声鲁棒性分析',0)
p('姓名：待补充    学号：待补充    课程：深度学习')
p('代码仓库：尚未上传 GitHub；可复现实验代码随报告提供。')
h('摘要')
p(f'针对低分辨率、小样本条件下的手写数字识别，比较支持向量机、多层感知机与小型卷积神经网络，并考察训练时加入高斯噪声的影响。采用 Digits 数据集，固定分层划分训练集、验证集和测试集，神经网络分别运行五个随机种子。在干净测试集上，SVM、MLP、CNN 和噪声增强 CNN 的准确率分别为 {pct("SVM")}%、{pct("MLP")}%、{pct("CNN")}% 和 {pct("CNN+noise")}%。在噪声标准差为 0.3 时，普通 CNN 与增强 CNN 的准确率分别为 {pct("CNN",.3)}% 和 {pct("CNN+noise",.3)}%。结果用于分析小样本分类中的模型选择与增强策略取舍，不作为真实拍照数字识别能力的证明。')
p('关键词：手写数字分类；支持向量机；卷积神经网络；噪声增强；可复现实验')
h('1 研究问题与研究价值')
p('手写数字分类是图像分类的基础任务。在低分辨率、训练样本有限的情况下，模型复杂度是否会带来实际收益，需要用对照实验回答。对于课程实践，选用计算量较小的公开数据，可将主要精力放在数据划分、指标计算、实验控制和结果解释上。')
p('本研究回答两个具体问题：第一，在相同训练样本和测试条件下，核方法、全连接网络和卷积网络的分类效果及训练开销如何；第二，在网络结构不变的情况下，仅加入训练噪声，能否提高受噪声污染图像的识别准确率，以及是否损失干净图像的性能。')
p('研究目标是建立可运行、可核查的分类实验，并比较方法适用条件。本文不提出新的分类算法，主要工作是统一实验流程、实施配对对照并分析失败案例。')

page(); h('2 数据来源与实验环境')
p('使用 scikit-learn 的 load_digits 接口加载 Digits 数据集[1]。该接口包含 1,797 张 8×8 灰度数字图像，类别为 0 至 9，像素原始取值为 0 至 16。它是 UCI 手写数字数据的一部分，与 28×28 的 MNIST 数据集不同。本文未使用外部训练图像或预训练模型。')
p(f'将全部像素除以 16，缩放至 [0,1]。先以随机种子 2026 分层留出 20% 作为测试集，再从剩余样本中分层留出 25% 作为验证集，最终训练、验证、测试样本数分别为 {E["n_train"]}、{E["n_val"]}、{E["n_test"]}。所有模型共享相同索引；固定范围缩放无需从测试集估计参数。')
table(['集合','样本数','用途'],[['训练集',E['n_train'],'拟合模型参数'],['验证集',E['n_val'],'选择 SVM 的 C 与神经网络检查点'],['测试集',E['n_test'],'最终准确率、F1 和噪声评价']])
p('该划分为样本级分层随机划分，未根据书写者身份分组。不同集合可能存在同一书写者，因此结果只支持本数据分布下的判断，不能解释为跨书写者泛化性能。')
h('2.1 软件与硬件条件')
p(f'实验在 Windows 系统的本地 CPU 上执行。Python {E["python"]}，NumPy {E["numpy"]}，scikit-learn {E["sklearn"]}，PyTorch {E["torch"]}。PyTorch 使用 4 个计算线程并启用确定性算法。计算机配有 RTX 4050 Laptop GPU，但本实验使用 CPU，以便降低复现门槛。')
h('2.2 实现与数据记录')
p('experiment.py 完成数据读取、划分、训练、验证集选择、测试和绘图。程序保存数据及索引、每次运行的预测值、指标表、神经网络权重和逐轮训练记录。environment.json 记录版本、线程数、数据及脚本的 SHA-256 摘要，可用于识别后续复现是否使用相同输入。')
p('执行逻辑为：读取数据 → 固定划分及缩放 → 训练与验证集选择 → 冻结模型 → 干净及受噪测试 → 汇总五次训练结果。训练集和验证集保持分离，不使用测试准确率选择超参数、检查点或随机种子。')

page(); h('3 分类方法与实现')
h('3.1 支持向量机与多层感知机')
p(f'支持向量机（support vector machine，SVM）使用径向基函数核 K(x,z)=exp(−γ‖x−z‖²)。将图像展平为 64 维向量，调用 scikit-learn SVC[2]，γ 使用 scale 设置。在 C∈{{1,10}} 中按照干净验证集准确率选择，实际得到 C={E["svm_C"]}；若并列，优先较小 C。SVM 为传统非线性分类基线。')
p('多层感知机（multilayer perceptron，MLP）采用 64→64→32→10 的全连接结构，两个隐藏层后使用 ReLU。它可以学习非线性特征，但没有显式利用图像的局部空间结构，是连接传统方法与卷积网络的中间对照。')
h('3.2 小型卷积神经网络')
p('卷积神经网络（convolutional neural network，CNN）使用两个卷积块，每个卷积后依次进行 ReLU 和 2×2 最大池化。卷积核均为 3×3，步长 1、填充 1；两个卷积层分别输出 16、32 个通道。卷积运算通过局部连接和权重共享提取空间特征[3]。')
table(['阶段','输出形状','操作'],[['输入','1×8×8','归一化灰度图'],['卷积块一','16×4×4','Conv 1→16、ReLU、MaxPool'],['卷积块二','32×2×2','Conv 16→32、ReLU、MaxPool'],['分类头','10','Flatten 128→64、ReLU、64→10']])
p('MLP 与 CNN 均最小化多类别交叉熵 L=−(1/N)∑ᵢ log p(yᵢ|xᵢ)，优化器为 Adam，学习率 0.001，权重衰减 0.0001，批量大小 64。每次训练固定进行 60 轮；保存干净验证集准确率最高的检查点，并列时保留较早的轮次。网络输出为 logits，损失函数内部完成所需归一化。')
h('3.3 噪声增强消融')
p('CNN+noise 与 CNN 的网络、优化器及轮数完全相同，唯一有意改变的训练因素是：每个批次在线加入标准差 0.2 的独立高斯噪声，再截断至 [0,1]。增强不改变训练样本数量；验证集保持干净。该对照检验此增强流程的总体影响，不将差异解释为新的算法贡献。')

page(); h('4 实验设计与干净测试结果')
p('神经网络分别以 11、22、33、44、55 五个随机种子训练，控制初始化、批次顺序与增强噪声。SVM 没有随机训练过程，只拟合一次。所有模型的结构、训练预算、候选 C 和噪声强度均在本轮实验中固定；未在观察测试结果后进行多轮调参。')
p('准确率定义为正确预测数除以测试样本数。Macro-F1 是十个类别各自 F1 的算术平均，用来补充整体准确率[4]。下表的“±”表示五个训练随机种子之间的样本标准差，不是置信区间；SVM 用单次数值表示。')
body=[]
for n in S:
    body.append([n,pct(n) if n=='SVM' else pm(n),f'{mean(n,0,"macro_f1"):.4f}' if n=='SVM' else pm(n,0,'macro_f1',1),f'{mean(n,0,"train_seconds"):.2f}'])
table(['方法','准确率 %','Macro-F1','训练时间 秒'],body)
p('表 1  干净测试集结果。训练时间为本机 CPU 墙钟时间；神经网络取五次均值，包含 60 轮训练及验证；SVM 时间包含两个候选 C 的拟合与验证。时间口径反映实际流程开销，不能直接解释为纯算法计算复杂度。')
image('confusion.png',15.8,'图 1  干净测试混淆矩阵。SVM 为唯一运行；CNN 固定展示种子 11，未按测试表现挑选。行是真实类别，列是预测类别。')
best=max(S,key=lambda n:mean(n))
p(f'在当前划分和训练预算下，干净测试准确率最高的方法为 {best}。SVM 的准确率为 {pct("SVM")}%，CNN 五次均值为 {pct("CNN")}%，二者相差 {(mean("CNN")-mean("SVM"))*100:+.2f} 个百分点。这个结果强调模型比较必须依赖具体数据条件；小样本任务不能预设卷积网络必然优于核方法。')
p('测试集仅有 360 张图像，单个样本对应约 0.28 个百分点。小幅度差异应结合预测错误数量和随机训练波动理解，本文没有进行显著性检验。')

page(); h('5 噪声鲁棒性与消融结果')
p('仅对测试图像加入高斯噪声：x′=clip(x+σε,0,1)，其中 ε 的各像素独立服从标准正态分布，σ∈{0,0.1,0.2,0.3,0.4}。同一测试样本的基础噪声在所有模型、训练种子和强度间共享，仅缩放 σ，避免模型面对不同随机污染。该评价模拟像素扰动，不代表所有实际成像退化。')
image('robustness.png',15.8,'图 2  不同噪声强度下的测试准确率。误差线为五个训练种子的样本标准差；每个强度只有一组配对测试噪声，未估计噪声实现的不确定性。')
table(['方法','σ=0','σ=0.2','σ=0.3','σ=0.4'],[[n,*[pct(n,s) for s in [0,.2,.3,.4]]] for n in S])
p('表 2  噪声测试准确率，单位为 %；神经网络取五个种子的均值。')
p(f'在 σ=0.3 时，噪声增强使 CNN 准确率由 {pct("CNN",.3)}% 变为 {pct("CNN+noise",.3)}%，差值为 {(mean("CNN+noise",.3)-mean("CNN",.3))*100:+.2f} 个百分点；干净测试集上的变化为 {(mean("CNN+noise")-mean("CNN"))*100:+.2f} 个百分点。这两项应联合考虑，不能仅根据受噪场景给出总体优劣判断。')
p('由于增强噪声与评价噪声同属加性高斯分布，结果主要检验匹配扰动条件下的鲁棒性。增强会改变随机数消耗及后续批次顺序，因此相同种子并不意味着两个训练过程拥有完全一致的批次序列；五次重复用于降低对此类训练随机性的依赖。')
p('本实验不对增强标准差进行网格搜索，也未测试对抗扰动、模糊或旋转。若要判断增强是否能迁移至其他退化，应固定当前设置，在新测试集上另行验证。')

page(); h('6 失败案例与讨论')
image('errors.png',15.8,'图 3  种子 11 的 CNN 在干净测试集上按索引顺序选取的前六个错误案例；True 为真实标签，Pred 为预测标签。图像直接来自原始数据，未人工重绘。')
p('混淆矩阵与错误案例使汇总指标能够回到具体输入。8×8 图像中的笔画只占少量像素，局部缺失、连接或笔画位置变化可能使数字外观接近其他类别；这是可能的解释，当前实验没有单独操纵笔画形状，因而不能据此建立错误原因的因果结论。')
p('方法选择应同时考虑训练数据规模、分类效果和环境要求。SVM 直接利用展平像素构造非线性边界，实现简单；MLP 提供全连接非线性基线；CNN 利用空间局部结构，但本实验中的训练样本和分辨率限制了其优势发挥。噪声增强提供了可复查的训练因素对照，代价是模型的训练分布发生变化。')
p('本研究的主要边界包括：仅使用一个小型数据集和一次固定数据划分；五次重复反映训练随机性，没有覆盖数据划分差异；未按书写者独立划分；测试噪声只有一个随机实现；模型的调参预算没有做严格等计算量匹配。因此结论仅限于所报告配置，不构成算法排名。后续应优先验证不同划分和跨书写者测试，再扩展至 MNIST 或实际拍照数据，检验现有判断是否保持。')
h('7 结论与来源说明')
p(f'本实践完成了手写数字分类的数据处理、三类模型对比和噪声增强消融。干净测试集上 {best} 取得最高准确率；训练噪声对 CNN 在 σ=0.3 场景下的影响为 {(mean("CNN+noise",.3)-mean("CNN",.3))*100:+.2f} 个百分点。结果表明，课程实验中的模型选择需要同时检查干净性能、受噪性能和训练成本，并明确结论适用范围。')
p('数据通过 scikit-learn 公开接口获取；SVM 使用其现成实现；神经网络由 PyTorch 基础层实现。代码编写、实验执行、结果整理和报告初稿使用 OpenAI Codex 辅助，未使用虚构实验数据。提交者需阅读代码、复核结果并理解方法；本稿不声称已由学生独立完成上述验证。')
h('参考资料')
for t in ['[1] scikit-learn. load_digits 数据集接口与数据说明. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html',
          '[2] scikit-learn. SVC 支持向量分类器接口. https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html',
          '[3] PyTorch. Conv2d 卷积层文档. https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html',
          '[4] scikit-learn. f1_score 指标文档. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html']:
    para=d.add_paragraph(t); para.paragraph_format.line_spacing=1.0; para.paragraph_format.space_after=Pt(2)
    for run in para.runs: run.font.size=Pt(8)
d.save(ROOT/'手写数字分类技术报告_待补个人信息.docx')
print('report built')
