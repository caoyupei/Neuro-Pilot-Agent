#!/usr/bin/env python
"""
生成精简版简历 - 一页纸，突出重点
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn


def set_font(run, name='微软雅黑', size=10.5, bold=False):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn('w:eastAsia'), name)


def add_para(doc, text='', bold=False, size=10.5, align=None):
    p = doc.add_paragraph()
    if align:
        p.alignment = align
    if text:
        run = p.add_run(text)
        set_font(run, size=size, bold=bold)
    return p


def add_project(doc, title, role, bullets):
    """添加项目（精简版）"""
    p = doc.add_paragraph()
    run = p.add_run(title)
    set_font(run, size=11, bold=True)
    run = p.add_run(f'    {role}')
    set_font(run, size=10)

    for bullet in bullets:
        p = doc.add_paragraph(style='List Bullet')
        run = p.add_run(bullet)
        set_font(run, size=10)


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
    set_font(run, size=22, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('求职意向：算法工程师 / AI 应用开发工程师')
    set_font(run, size=12)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('182355457958 | cyp2997@tju.edu.cn | 2002年5月')
    set_font(run, size=10)

    # 分隔线
    p = doc.add_paragraph()
    run = p.add_run('─' * 60)
    set_font(run, size=8)

    # ===== 教育背景 =====
    add_para(doc, '教育背景', bold=True, size=12)

    p = doc.add_paragraph()
    run = p.add_run('天津大学 | 电子信息 | 硕士（GPA: 3.6/4）')
    set_font(run, size=10.5, bold=True)
    run = p.add_run('    2024.09 - 2027.06')
    set_font(run, size=10)

    p = doc.add_paragraph()
    run = p.add_run('天津大学 | 生物医学工程 | 本科（GPA: 3.4/4）')
    set_font(run, size=10.5, bold=True)
    run = p.add_run('    2020.09 - 2024.06')
    set_font(run, size=10)

    # 分隔线
    p = doc.add_paragraph()
    run = p.add_run('─' * 60)
    set_font(run, size=8)

    # ===== 项目经历 =====
    add_para(doc, '项目经历', bold=True, size=12)

    # 项目 1: Neuro-Pilot Agent（新增，最突出）
    add_project(doc,
        'Neuro-Pilot: BCI 领域智能研究助理 Agent',
        '2025.07 - 至今 | 项目负责人',
        [
            '基于 LangGraph 构建 7 节点 Agent 架构，集成 RAG 知识库（28 篇论文）、代码生成、沙盒执行、错误自修复能力，意图分类准确率 97.4%，代码可执行率 100%',
            '设计向量记忆系统（ChromaDB），支持跨会话语义检索与指代消解，Recall@5 = 100%',
            '技术栈：Python / LangChain / LangGraph / ChromaDB / DashScope API',
        ]
    )

    # 项目 2: FATNet（精简）
    add_project(doc,
        'FATNet: 时频双流自互适应脑电解码模型',
        '2025.09 - 2026.02 | 算法核心开发者',
        [
            '设计双流特征提取 + SE Block 自适应融合 + 多头注意力架构，解决跨范式脑电信号域偏移问题',
            '在 Physionet 和 BCI IV-2a 数据集准确率达 68.67%/78.28%，优于 EEG Conformer 基线，已申请发明专利',
        ]
    )

    # 项目 3: VR 康复系统（精简）
    add_project(doc,
        '沉浸式 VR 脑机接口康复系统',
        '2025.06 - 2025.08 | 核心研发成员',
        [
            '搭建 BCI-VR-FES 闭环系统，轮椅转向意图识别率 90%+，成果贡献至 MetaBCI 开源生态，已应用于医院临床康复',
        ]
    )

    # 分隔线
    p = doc.add_paragraph()
    run = p.add_run('─' * 60)
    set_font(run, size=8)

    # ===== 技能清单（精简） =====
    add_para(doc, '技能清单', bold=True, size=12)

    p = doc.add_paragraph()
    run = p.add_run('AI/ML：')
    set_font(run, size=10, bold=True)
    run = p.add_run('PyTorch、LangChain、LangGraph、Scikit-learn、ChromaDB')
    set_font(run, size=10)

    p = doc.add_paragraph()
    run = p.add_run('编程语言：')
    set_font(run, size=10, bold=True)
    run = p.add_run('Python（熟练）、Java（熟悉）、C++（了解）')
    set_font(run, size=10)

    p = doc.add_paragraph()
    run = p.add_run('工具环境：')
    set_font(run, size=10, bold=True)
    run = p.add_run('Git、Docker、Linux、Spring Boot、Redis')
    set_font(run, size=10)

    # 分隔线
    p = doc.add_paragraph()
    run = p.add_run('─' * 60)
    set_font(run, size=8)

    # ===== 荣誉奖项 =====
    add_para(doc, '荣誉奖项', bold=True, size=12)

    p = doc.add_paragraph()
    run = p.add_run('国家奖学金（2023-2025） | 校级三好学生 | 蓝桥杯编程竞赛一等奖')
    set_font(run, size=10)

    # 保存
    output = 'D:/Neuro-Pilot-Agent/校招简历_精简版.docx'
    doc.save(output)
    print(f'[OK] 简历已生成: {output}')


if __name__ == '__main__':
    main()
