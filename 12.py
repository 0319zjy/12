import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

def get_student_data():
    """生成模拟学生数据"""
    np.random.seed(42)
    
    majors = ['计算机科学', '数据科学', '软件工程', '人工智能', 
              '大数据管理', '信息系统', '网络安全', '物联网工程']
    
    data = []
    for i in range(300):
        major = np.random.choice(majors)
        
        # 不同专业的性别比例设置
        if major in ['计算机科学', '软件工程', '网络安全']:
            gender = '男' if np.random.random() < 0.7 else '女'
        elif major in ['数据科学', '大数据管理']:
            gender = '男' if np.random.random() < 0.4 else '女'
        else:
            gender = '男' if np.random.random() < 0.5 else '女'
        
        # 根据专业生成不同的特征
        if major == '大数据管理':
            study_hours = np.random.normal(25, 3)
            attendance = np.random.normal(0.85, 0.1)
            homework_rate = np.random.normal(0.88, 0.1)
        elif major == '人工智能':
            study_hours = np.random.normal(28, 2)
            attendance = np.random.normal(0.88, 0.08)
            homework_rate = np.random.normal(0.90, 0.08)
        else:
            study_hours = np.random.normal(22, 4)
            attendance = np.random.normal(0.80, 0.12)
            homework_rate = np.random.normal(0.82, 0.15)
        
        # 确保值在合理范围内
        study_hours = max(10, min(40, study_hours))
        attendance = max(0.5, min(1.0, attendance))
        homework_rate = max(0.5, min(1.0, homework_rate))
        
        # 生成考试成绩
        midterm = np.random.normal(75, 10)
        
        # 期末成绩计算（基于其他特征）
        final_score = (
            0.3 * midterm +
            0.25 * (attendance * 100) +
            0.2 * (homework_rate * 100) +
            0.1 * study_hours +
            0.15 * np.random.normal(80, 10)
        )
        final_score = max(0, min(100, final_score))
        
        data.append({
            '学号': f'2023{1000 + i:04d}',
            '姓名': f'学生{i+1:03d}',
            '性别': gender,
            '专业': major,
            '每周学习时长': round(study_hours, 1),
            '上课出勤率': round(attendance, 3),
            '期中考试分数': round(midterm, 1),
            '作业完成率': round(homework_rate, 3),
            '期末考试分数': round(final_score, 1),
            '绩点': round(final_score / 100 * 4, 2)
        })
    
    return pd.DataFrame(data)

def add_sidebar_menu():
    """创建侧边栏导航菜单"""
    with st.sidebar:
        st.markdown("## 导航菜单")
        page = st.radio(
            "选择页面",
            ["项目介绍", "专业数据分析", "成绩预测"],
            label_visibility="collapsed"
        )
        return page

def show_intro_page(df):
    """显示项目介绍页面"""
    st.title("🎓 学生成绩分析与预测系统")
    
    # 项目概述部分
    st.header("项目概述")
    st.write("""
    本项目是一个基于Streamlit的学生成绩分析平台，通过数据可视化和机器学习技术，
    帮助教育工作者和学生深入了解学业表现，并预测期末考试成绩。
    """)
    
    # 主要特点部分
    st.header("主要特点")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        - **数据可视化**: 多维度展示学生学业数据
        - **专业分析**: 按专业分类的详细统计分析
        """)
        
        # 示例图表1：成绩分布柱状图
        fig1 = px.histogram(
            df, 
            x='期末考试分数',
            title='期末成绩分布',
            nbins=20,
            color_discrete_sequence=['#3498DB']
        )
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        st.markdown("""
        - **智能预测**: 基于机器学习模型的成绩预测
        - **学习建议**: 根据预测结果提供个性化反馈
        """)
        
        # 示例图表2：专业分布饼图
        major_counts = df['专业'].value_counts()
        fig2 = px.pie(
            values=major_counts.values,
            names=major_counts.index,
            title='专业分布'
        )
        st.plotly_chart(fig2, use_container_width=True)
    
    st.divider()
    
    # 项目目标部分
    st.header("项目目标")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("目标一")
        st.markdown("""
        ### 分析影响因素
        - 识别关键学习指标
        - 探索成绩相关因素
        - 提供数据支持决策
        """)
    
    with col2:
        st.subheader("目标二")
        st.markdown("""
        ### 可视化展示
        - 专业对比分析
        - 性别差异研究
        - 学习模式识别
        """)
    
    with col3:
        st.subheader("目标三")
        st.markdown("""
        ### 成绩预测
        - 机器学习模型
        - 个性化预测
        - 及时干预预警
        """)
    
    st.divider()
    
    # 技术架构部分
    st.header("技术架构")
    
    tech_cols = st.columns(4)
    
    with tech_cols[0]:
        st.markdown("""
        ### 前端框架
        **Streamlit**
        """)
    
    with tech_cols[1]:
        st.markdown("""
        ### 数据处理
        **Pandas**  
        **NumPy**
        """)
    
    with tech_cols[2]:
        st.markdown("""
        ### 可视化
        **Plotly**  
        **Matplotlib**
        """)
    
    with tech_cols[3]:
        st.markdown("""
        ### 机器学习
        **Scikit-learn**
        """)

def show_analysis_page(df):
    """显示专业数据分析页面"""
    st.title("📈 专业数据分析")
    
    # 1. 各专业男女性别比例
    st.header("1. 各专业男女性别比例")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # 创建性别比例柱状图
        gender_counts = df.groupby(['专业', '性别']).size().unstack(fill_value=0)
        
        fig1 = go.Figure()
        
        fig1.add_trace(go.Bar(
            name='男',
            x=gender_counts.index,
            y=gender_counts['男'],
            marker_color='#3498DB'
        ))
        
        fig1.add_trace(go.Bar(
            name='女',
            x=gender_counts.index,
            y=gender_counts['女'],
            marker_color='#E74C3C'
        ))
        
        fig1.update_layout(
            title='各专业男女性别分布',
            barmode='group',
            xaxis_tickangle=-45,
            height=400
        )
        
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        # 性别比例数据表格
        st.subheader("性别比例数据")
        
        gender_summary = []
        for major in df['专业'].unique():
            major_data = df[df['专业'] == major]
            male_count = len(major_data[major_data['性别'] == '男'])
            female_count = len(major_data[major_data['性别'] == '女'])
            total = male_count + female_count
            
            gender_summary.append({
                '专业': major,
                '男生': male_count,
                '女生': female_count,
                '男生比例': f'{(male_count/total*100):.1f}%',
                '女生比例': f'{(female_count/total*100):.1f}%'
            })
        
        summary_df = pd.DataFrame(gender_summary)
        st.dataframe(summary_df, height=400)
    
    st.divider()
    
    # 2. 各专业学习指标对比
    st.header("2. 各专业学习指标对比")
    
    # 计算各专业平均指标
    metrics_df = df.groupby('专业').agg({
        '每周学习时长': 'mean',
        '上课出勤率': 'mean',
        '期中考试分数': 'mean',
        '期末考试分数': 'mean',
        '作业完成率': 'mean'
    }).round(2)
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # 创建折线柱状组合图
        fig2 = go.Figure()
        
        # 添加柱状图（期中考试分数）
        fig2.add_trace(go.Bar(
            name='期中平均分',
            x=metrics_df.index,
            y=metrics_df['期中考试分数'],
            marker_color='#2ECC71'
        ))
        
        # 添加折线图（期末考试分数）
        fig2.add_trace(go.Scatter(
            name='期末平均分',
            x=metrics_df.index,
            y=metrics_df['期末考试分数'],
            mode='lines+markers',
            line=dict(color='#E74C3C', width=3),
            marker=dict(size=8)
        ))
        
        fig2.update_layout(
            title='各专业期中期末平均分对比',
            xaxis_tickangle=-45,
            height=400
        )
        
        st.plotly_chart(fig2, use_container_width=True)
    
    with col2:
        # 详细数据表格
        st.subheader("详细数据")
        
        display_df = metrics_df.copy()
        display_df['上课出勤率'] = (display_df['上课出勤率'] * 100).round(1).astype(str) + '%'
        display_df['作业完成率'] = (display_df['作业完成率'] * 100).round(1).astype(str) + '%'
        
        st.dataframe(display_df, height=400)
    
    st.divider()
    
    # 3. 各专业出勤率分析
    st.header("3. 各专业出勤率分析")
    
    # 计算出勤率数据
    attendance_stats = df.groupby('专业')['上课出勤率'].mean().sort_values(ascending=False)
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # 创建出勤率热力图
        fig3 = go.Figure()
        
        fig3.add_trace(go.Bar(
            x=attendance_stats.index,
            y=attendance_stats.values * 100,
            marker_color='#9B59B6'
        ))
        
        fig3.update_layout(
            title='各专业平均上课出勤率',
            xaxis_tickangle=-45,
            yaxis_title='平均出勤率 (%)',
            height=400
        )
        
        st.plotly_chart(fig3, use_container_width=True)
    
    with col2:
        # 出勤率排名表格
        st.subheader("出勤率排名")
        
        attendance_rank = pd.DataFrame({
            '专业': attendance_stats.index,
            '平均出勤率': (attendance_stats.values * 100).round(1),
            '排名': range(1, len(attendance_stats) + 1)
        })
        
        st.dataframe(attendance_rank[['排名', '专业', '平均出勤率']], height=400)
    
    st.divider()
    
    # 4. 大数据管理专业专项分析
    st.header("4. 大数据管理专业专项分析")
    
    big_data_df = df[df['专业'] == '大数据管理']
    
    if not big_data_df.empty:
        # 关键指标展示
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            avg_attendance = big_data_df['上课出勤率'].mean() * 100
            st.metric("平均出勤率", f"{avg_attendance:.1f}%")
        
        with col2:
            avg_final = big_data_df['期末考试分数'].mean()
            st.metric("期末平均分", f"{avg_final:.1f}")
        
        with col3:
            avg_study_hours = big_data_df['每周学习时长'].mean()
            st.metric("周均学习时长", f"{avg_study_hours:.1f}小时")
        
        with col4:
            avg_gpa = big_data_df['绩点'].mean()
            st.metric("平均绩点", f"{avg_gpa:.2f}")
        
        # 成绩分布和出勤率柱状图
        col1, col2 = st.columns(2)
        
        with col1:
            # 成绩分布柱状图（按分数段分组）
            score_bins = [0, 60, 70, 80, 90, 100]
            score_labels = ['0-59', '60-69', '70-79', '80-89', '90-100']
            big_data_df['分数段'] = pd.cut(big_data_df['期末考试分数'], bins=score_bins, labels=score_labels)
            score_counts = big_data_df['分数段'].value_counts().sort_index()
            
            fig4 = go.Figure()
            
            fig4.add_trace(go.Bar(
                x=score_counts.index,
                y=score_counts.values,
                marker_color=['#E74C3C', '#F39C12', '#F1C40F', '#2ECC71', '#27AE60'],
                text=score_counts.values,
                textposition='auto'
            ))
            
            fig4.update_layout(
                title='大数据管理专业期末成绩分布',
                xaxis_title='分数段',
                yaxis_title='学生人数',
                height=400
            )
            
            st.plotly_chart(fig4, use_container_width=True)
        
        with col2:
            # 出勤率分布柱状图（按出勤率段分组）
            attendance_bins = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            attendance_labels = ['50-59%', '60-69%', '70-79%', '80-89%', '90-100%']
            big_data_df['出勤率段'] = pd.cut(big_data_df['上课出勤率'], bins=attendance_bins, labels=attendance_labels)
            attendance_counts = big_data_df['出勤率段'].value_counts().sort_index()
            
            fig5 = go.Figure()
            
            fig5.add_trace(go.Bar(
                x=attendance_counts.index,
                y=attendance_counts.values,
                marker_color=['#E74C3C', '#F39C12', '#F1C40F', '#2ECC71', '#27AE60'],
                text=attendance_counts.values,
                textposition='auto'
            ))
            
            fig5.update_layout(
                title='大数据管理专业出勤率分布',
                xaxis_title='出勤率段',
                yaxis_title='学生人数',
                height=400
            )
            
            st.plotly_chart(fig5, use_container_width=True)
        
        # 学习时长与成绩关系柱状图
        st.subheader("学习时长与成绩关系")
        
        # 按学习时长分组
        study_bins = [10, 15, 20, 25, 30, 35, 40]
        study_labels = ['10-15h', '15-20h', '20-25h', '25-30h', '30-35h', '35-40h']
        big_data_df['学习时长段'] = pd.cut(big_data_df['每周学习时长'], bins=study_bins, labels=study_labels)
        study_avg_scores = big_data_df.groupby('学习时长段')['期末考试分数'].mean()
        
        fig6 = go.Figure()
        
        fig6.add_trace(go.Bar(
            x=study_avg_scores.index,
            y=study_avg_scores.values,
            marker_color='#3498DB',
            text=study_avg_scores.round(1),
            textposition='auto'
        ))
        
        fig6.update_layout(
            title='不同学习时长段的平均期末成绩',
            xaxis_title='每周学习时长',
            yaxis_title='平均期末成绩',
            height=400
        )
        
        st.plotly_chart(fig6, use_container_width=True)
        
        # 显示学生名单
        st.subheader("学生名单")
        st.dataframe(
            big_data_df[['学号', '姓名', '性别', '期中考试分数', '期末考试分数', '绩点']].sort_values('期末考试分数', ascending=False),
            use_container_width=True
        )
    else:
        st.warning("没有找到大数据管理专业的数据")

def show_prediction_page(df):
    """显示成绩预测页面"""
    st.title("🔮 个人期末成绩预测")
    st.info("请输入您的个人学习信息，系统将为您预测期末成绩并提供个性化学习建议")
    
    # 训练模型
    with st.spinner("正在加载预测模型..."):
        model, le_gender, le_major, scaler = train_prediction_model(df)
    
    # 输入表单
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("👤 个人基本信息")
        student_id = st.text_input("学号", value="202310001", placeholder="输入您的学号")
        gender = st.selectbox("性别", ["男", "女"], index=0)
        major = st.selectbox("专业", df['专业'].unique().tolist(), index=0)
    
    with col2:
        st.header("📚 学习表现数据")
        
        col_hours, col_attendance = st.columns(2)
        with col_hours:
            study_hours = st.slider("每周学习时长(小时)", 10.0, 40.0, 25.0, 0.5, 
                                  help="您平均每周投入学习的时间")
        with col_attendance:
            attendance = st.slider("上课出勤率(%)", 50, 100, 85, 1,
                                 help="您本学期的实际出勤百分比")
        
        col_midterm, col_homework = st.columns(2)
        with col_midterm:
            midterm_score = st.slider("期中考试分数", 0.0, 100.0, 75.0, 0.5,
                                    help="您本学期的期中考试成绩")
        with col_homework:
            homework_rate = st.slider("作业完成率(%)", 50, 100, 85, 1,
                                    help="您已完成作业的比例")
    
    # 准备输入数据
    input_data = pd.DataFrame({
        '性别': [gender],
        '专业': [major],
        '每周学习时长': [study_hours],
        '上课出勤率': [attendance / 100],
        '期中考试分数': [midterm_score],
        '作业完成率': [homework_rate / 100]
    })
    
    # 预测按钮和结果展示
    if st.button("🔍 开始个人成绩预测", use_container_width=True, type="primary", 
                help="基于您的输入数据计算预测结果"):
        with st.spinner("正在分析您的个人数据..."):
            # 转换分类变量
            input_data['性别'] = le_gender.transform(input_data['性别'])
            input_data['专业'] = le_major.transform(input_data['专业'])
            
            # 标准化数值特征
            numerical_cols = ['每周学习时长', '上课出勤率', '期中考试分数', '作业完成率']
            input_data[numerical_cols] = scaler.transform(input_data[numerical_cols])
            
            # 进行预测
            predicted_score = model.predict(input_data)[0]
            predicted_score = max(0, min(100, predicted_score))
            
            # 显示预测结果
            st.markdown("---")
            st.markdown('<div style="background-color: #f0f8ff; padding: 20px; border-radius: 10px; border-left: 5px solid #1e90ff;">', 
                       unsafe_allow_html=True)
            
            if predicted_score >= 60:
                st.success(f"""
                ### 🎯 个人预测结果：表现良好！
                
                **您的预测期末成绩: {predicted_score:.1f}分** ✨
                
                📊 专业平均参考值：{df['期末考试分数'].mean():.1f}分
                """)
                
                # 个人等级标识
                if predicted_score >= 90:
                    grade_icon = "🏆 A+ 优秀"
                elif predicted_score >= 80:
                    grade_icon = "🥇 A 良好"
                elif predicted_score >= 70:
                    grade_icon = "🥈 B 中等"
                else:
                    grade_icon = "🥉 C 及格"
                
                st.markdown(f"**预测等级：{grade_icon}**")
                
                # 个性化建议（根据成绩区间）
                if predicted_score >= 85:
                    advice = "🎉 保持当前学习节奏，重点攻克难点！"
                elif predicted_score >= 70:
                    advice = "💪 继续努力，适当增加学习时间！"
                else:
                    advice = "⚠️ 建议增加学习投入，寻求老师帮助！"
                
                st.info(advice)
                
            else:
                st.error(f"""
                ### 🚨 预测提醒：需要加强！
                
                **您的预测期末成绩: {predicted_score:.1f}分** ⚠️
                
                📊 专业平均参考值：{df['期末考试分数'].mean():.1f}分
                """)
                
                st.warning("""
                **紧急建议：**
                1. 🕒 立即增加每周学习时间（建议提升至25小时以上）
                2. 🏫 提高出勤率至90%以上
                3. ✅ 确保作业100%完成
                4. 📝 重点复习期中薄弱环节
                5. 🆘 及时联系导师辅导
                """)
            
            # 详细分析（对比图表）
            st.markdown("---")
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("🎯 您的预测成绩", f"{predicted_score:.1f}分", 
                         f"专业平均：{df['期末考试分数'].mean():.1f}分")
            
            with col2:
                st.metric("📈 预测状态", 
                         "优秀" if predicted_score >= 85 else 
                         "良好" if predicted_score >= 70 else 
                         "及格" if predicted_score >= 60 else "需努力",
                         delta=f"{predicted_score:.1f}/100")
            
            # 个人学习建议卡片
            st.markdown("### 📋 个性化学习建议")
            suggestions = []
            
            if study_hours < 20:
                suggestions.append("🕒 建议每周增加至少5小时学习时间")
            if attendance < 0.9:
                suggestions.append("🏫 请尽量保证全勤（当前出勤率较低）")
            if homework_rate < 0.9:
                suggestions.append("✅ 作业完成率有待提高（影响最终成绩）")
            if midterm_score < 70:
                suggestions.append("📝 期中基础较弱，建议重点复习")
            
            if not suggestions:
                st.success("✅ 当前学习状态良好，保持即可！")
            else:
                for i, suggestion in enumerate(suggestions, 1):
                    st.warning(f"{i}. {suggestion}")
            
            st.markdown('</div>', unsafe_allow_html=True)

def train_prediction_model(df):
    """训练预测模型"""
    # 准备数据
    X = df[['性别', '专业', '每周学习时长', '上课出勤率', '期中考试分数', '作业完成率']].copy()
    y = df['期末考试分数']
    
    # 编码分类变量
    le_gender = LabelEncoder()
    le_major = LabelEncoder()
    
    X['性别'] = le_gender.fit_transform(X['性别'])
    X['专业'] = le_major.fit_transform(X['专业'])
    
    # 标准化数值特征
    scaler = StandardScaler()
    numerical_cols = ['每周学习时长', '上课出勤率', '期中考试分数', '作业完成率']
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    
    # 训练模型
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    return model, le_gender, le_major, scaler

def main():
    """主函数"""
    # 设置页面配置
    st.set_page_config(
        page_title="学生成绩分析与预测系统",
        page_icon="📊",
        layout="wide"
    )
    
    # 获取数据
    df = get_student_data()
    
    # 添加侧边栏菜单
    page = add_sidebar_menu()
    
    # 根据选择的页面显示相应内容
    if page == "项目介绍":
        show_intro_page(df)
    elif page == "专业数据分析":
        show_analysis_page(df)
    elif page == "成绩预测":
        show_prediction_page(df)

if __name__ == "__main__":
    main()
