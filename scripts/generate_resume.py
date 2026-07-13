#!/usr/bin/env python
"""
生成优化后的简历 docx 文件
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn


def set_run_font(run, font_name='微软雅黑', font_size=10.5, bold=False):
    """设置 run 的字体"""
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn('w:eastAsia'), font_name)


def add_heading(doc, text, level=1):
    """添加标题"""
    p = doc.add_paragraph()
    run = p.add_run(text)
    set_run_font(run, font_size=14, bold=True)
    return p


def add_subtitle(doc, text, date='', bold=True):
    """添加子标题（带日期）"""
    p = doc.add_paragraph()
    run = p.add_run(text)
    set_run_font(run, font_size=11, bold=bold)
    if date:
        run = p.add_run(f'\t{date}')
        set_run_font(run, font_size=10)
    return p


def add_text(doc, label, content):
    """添加带标签的文本"""
    p = doc.add_paragraph()
    if label:
        run = p.add_run(label)
        set_run_font(run, font_size=10, bold=True)
    run = p.add_run(content)
    set_run_font(run, font_size=10)
    return p


def add_bullet(doc, text):
    """添加列表项"""
    p = doc.add_paragraph(style='List Bullet')
    run = p.add_run(text)
    set_run_font(run, font_size=10)
    return p


def main():
    doc = Document()

    # 设置默认字体
    style = doc.styles['Normal']
    style.font.name = '微软雅黑'
    style.font.size = Pt(10.5)
    style._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

    # ===== 个人信息 =====
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('曹愉培')
    set_run_font(run, font_size=22, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('求职意向：算法工程师 / AI 应用开发工程师')
    set_run_font(run, font_size=12)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('182355457958 | cyp2997@tju.edu.cn | 2002年5月')
    set_run_font(run, font_size=10)

    doc.add_paragraph('─' * 50)

    # ===== 教育背景 =====
    add_heading(doc, '教育背景')

    add_subtitle(doc, '天津大学 | 硕士 | 电子信息（GPA: 3.6/4）', '2024.09 - 2027.06')
    add_text(doc, '', '主修课程：人工智能与模式识别、医学云计算与大数据挖掘、数据分析与数据挖掘、脑机交互导论')
    add_text(doc, '', '论文研究：基于多模态的方言语音智能识别方法，获得科大讯飞实验室资助（2024.03-2025.02）')

    add_subtitle(doc, '天津大学 | 本科 | 生物医学工程（GPA: 3.4/4）', '2020.09 - 2024.06')
    add_text(doc, '', '主修课程：信号与系统、人工智能导论、生物医学电子学、模拟电路、数字电路')

    doc.add_paragraph('─' * 50)

    # ===== 项目经历 =====
    add_heading(doc, '项目经历')

    # 项目 1: Neuro-Pilot Agent
    add_subtitle(doc, '1. Neuro-Pilot: 基于 LangGraph 的 BCI 领域智能研究助理 Agent', '2025.07 - 至今 | 项目负责人')
    add_text(doc, '项目背景：', '脑机接口领域研究者在文献调研、代码开发、实验调试等环节存在效率瓶颈，本项目构建了一个领域专用的 AI 研究助理，实现从知识检索到代码生成的自动化工作流。')

    add_text(doc, '核心工作：', '')
    bullets = [
        'RAG 知识库构建：基于 ChromaDB 向量数据库集成 28 篇 BCI 核心论文，通过通义千问 text-embedding-v2 模型实现 1536 维语义向量化，检索 Recall@5 达 100%',
        'Agent 架构设计：基于 LangGraph 状态图框架设计 7 节点编排架构，实现意图分类、知识检索、代码生成、沙盒执行、错误反思的完整闭环，意图分类准确率 97.4%',
        '向量记忆系统：设计基于向量检索的持久化记忆机制，支持跨会话语义召回与指代消解，实现多轮对话上下文连贯',
        'Self-Healing Loop：实现代码执行失败后的自动诊断与修复机制，代码可执行率达 100%',
    ]
    for bullet in bullets:
        add_bullet(doc, bullet)

    add_text(doc, '技术栈：', 'Python / LangChain / LangGraph / ChromaDB / DashScope API / arXiv API')

    # 项目 2: FATNet
    add_subtitle(doc, '2. 基于时频双流的自互适应脑电解码模型（FATNet）', '2025.09 - 2026.02 | 算法核心开发者')
    add_text(doc, '项目背景：', '针对运动执行与运动想象脑电信号间存在的分布异构及域偏移问题，提出并构建了 FATNet 深度解码模型。')

    add_text(doc, '核心工作：', '')
    bullets = [
        '算法架构设计：基于 PyTorch 框架搭建底层代码逻辑，实现从非平稳脑电信号预处理、多维特征提取到自适应特征对齐的完整算法链路',
        '核心模块研发：设计双流并行特征提取机制，利用对数方差小波分支精准捕获脑电节律分布，协同多尺度卷积提取瞬态时空模式；引入 SE Block 构建自适应融合层，通过显式建模通道依赖实现特征权重自动重校准；后端结合多头自注意力与时序卷积网络，将异构源域与目标域信号映射至统一的高维潜在空间',
        '性能优化与验证：在 Physionet 和 BCI IV-2a 数据集进行跨范式测试，两类任务平均准确率达 68.67% 与 78.28%，全面优于 EEG Conformer 等基线模型；多受试者测试标准差降至 8.41%，鲁棒性与泛化能力显著提升',
        '系统集成与专利落地：将算法成果工程化，主导开发阶梯式脑机互适应训练系统，相关技术方案已申请发明专利',
    ]
    for bullet in bullets:
        add_bullet(doc, bullet)

    add_text(doc, '技术栈：', 'Python / PyTorch / MNE / NumPy / SciPy')

    # 项目 3: VR 康复系统
    add_subtitle(doc, '3. 沉浸式 VR 脑机接口康复系统', '2025.06 - 2025.08 | 核心研发成员')
    add_text(doc, '项目背景：', '构建 BCI-VR-FES 闭环康复系统，集成国产 3D 引擎、MetaBCI 平台、博睿康脑电及自研 36 通道功能性电刺激（FES）设备。')

    add_text(doc, '核心工作：', '')
    bullets = [
        '架构设计：主导搭建 BCI-VR-FES 闭环康复系统，实现从视觉刺激到外设控制的模块化协同',
        '代码开发：优化 MetaBCI 博睿康数据流解析模块，解决设备兼容与解包问题；新增数据段同步事件标签传递功能；开发 FES 联动模块，支持任意通道及脉宽、幅值等核心参数的独立调控',
        '监控方案：部署算法实时解码脑电信号，轮椅转向意图识别率达 90% 以上；打通"意图-反馈-动作"闭环，以解码指令实时触发 FES 完成手部抓握动作',
        '开源贡献：将优化后的解析及控制模块贡献至 MetaBCI 开源生态，已实际应用于医院临床康复',
    ]
    for bullet in bullets:
        add_bullet(doc, bullet)

    add_text(doc, '技术栈：', 'Python / MetaBCI / Unity / 串口通信 / 实时信号处理')

    doc.add_paragraph('─' * 50)

    # ===== 技能清单 =====
    add_heading(doc, '技能清单')

    table = doc.add_table(rows=6, cols=2)
    table.style = 'Table Grid'

    skills = [
        ('编程语言', 'Python（熟练）、Java（熟悉）、C++（了解）'),
        ('AI/ML 框架', 'PyTorch、LangChain、LangGraph、Scikit-learn'),
        ('数据处理', 'MNE、NumPy、Pandas、SciPy'),
        ('向量数据库', 'ChromaDB、FAISS'),
        ('后端开发', 'Spring Boot、MyBatis-Plus、Redis、RabbitMQ'),
        ('工具环境', 'Git、Docker、Linux、Maven、IntelliJ IDEA'),
    ]

    for i, (category, skill) in enumerate(skills):
        table.cell(i, 0).text = category
        table.cell(i, 1).text = skill
        for cell in [table.cell(i, 0), table.cell(i, 1)]:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    set_run_font(run, font_size=10)

    doc.add_paragraph('─' * 50)

    # ===== 荣誉奖项 =====
    add_heading(doc, '荣誉奖项')

    awards = [
        '2023-2025 学年 国家奖学金',
        '2023-2024 学年 校级三好学生',
        '2022 年 蓝桥杯编程竞赛一等奖',
    ]
    for award in awards:
        add_bullet(doc, award)

    doc.add_paragraph('─' * 50)

    # ===== 自我评价 =====
    add_heading(doc, '自我评价')

    evaluations = [
        '具备扎实的生物医学工程与人工智能交叉背景，熟悉脑机接口领域的信号处理与深度学习方法',
        '拥有完整的 AI Agent 开发经验，掌握 RAG、LangGraph、向量数据库等主流技术栈',
        '注重工程化落地，具备从算法研究到系统集成的全链路开发能力',
        '硕士阶段持续深耕 BCI 领域，兼具算法研究与工程实践能力',
    ]
    for eval in evaluations:
        add_bullet(doc, eval)

    # 保存文档
    output_path = 'D:/Neuro-Pilot-Agent/校招简历_优化版.docx'
    doc.save(output_path)
    print(f'[OK] 简历已生成: {output_path}')


if __name__ == '__main__':
    main()
