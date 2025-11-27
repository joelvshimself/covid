"""
Economic Recovery & Workforce Risk Dashboard
Ministry of Economy - Policy Analysis Tool

This dashboard analyzes COVID-19 impact on working-age populations,
workforce risk, and economic recovery indicators.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Economic Recovery & Workforce Risk Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Set style for seaborn and matplotlib
sns.set_style("whitegrid")
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except OSError:
    try:
        plt.style.use('seaborn-darkgrid')
    except OSError:
        plt.style.use('default')

# Color constants for consistent visualization
HIGHLIGHT_COLOR = "#007AFF"  # Vibrant blue for high-risk areas


@st.cache_data
def load_data():
    """
    Load and return all CSV files as dataframes.
    Returns: tuple of (deaths_by_age_df, table_data_df, vaccination_df)
    """
    try:
        deaths_by_age = pd.read_csv('WHO-COVID-19-global-monthly-death-by-age-data.csv')
        table_data = pd.read_csv('WHO-COVID-19-global-table-data.csv')
        vaccination = pd.read_csv('COV_VAC_UPTAKE_2021_2023.csv')
        return deaths_by_age, table_data, vaccination
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None, None


def clean_deaths_by_age(df):
    """
    Clean the deaths-by-age dataframe:
    - Convert Year and Month to integers
    - Create datetime column
    - Filter out null deaths
    """
    df = df.copy()
    
    # Convert Year and Month to integers, handling NaN
    df['Year'] = pd.to_numeric(df['Year'], errors='coerce').astype('Int64')
    df['Month'] = pd.to_numeric(df['Month'], errors='coerce').astype('Int64')
    
    # Create datetime column (first day of month)
    df['date'] = pd.to_datetime(
        df['Year'].astype(str) + '-' + df['Month'].astype(str) + '-01',
        errors='coerce'
    )
    
    # Keep only rows where Deaths is not null
    df = df[df['Deaths'].notna()].copy()
    
    # Convert Deaths to numeric
    df['Deaths'] = pd.to_numeric(df['Deaths'], errors='coerce')
    
    return df


def clean_table_data(df):
    """
    Clean the WHO table data:
    - Rename columns to snake_case
    - Select key columns
    """
    df = df.copy()
    
    # Rename key columns to snake_case
    rename_dict = {
        'Name': 'country_name',
        'WHO Region': 'who_region',
        'Cases - cumulative total per 100000 population': 'cases_cum_per100k',
        'Deaths - cumulative total per 100000 population': 'deaths_cum_per100k',
        'Cases - cumulative total': 'cases_cum_total',
        'Deaths - cumulative total': 'deaths_cum_total'
    }
    
    df = df.rename(columns=rename_dict)
    
    # Convert numeric columns
    numeric_cols = ['cases_cum_per100k', 'deaths_cum_per100k', 'cases_cum_total', 'deaths_cum_total']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    return df


def clean_vaccination_data(df):
    """
    Clean vaccination data:
    - Parse DATE to datetime
    - Aggregate to latest row per country
    """
    df = df.copy()
    
    # Parse DATE to datetime
    df['DATE'] = pd.to_datetime(df['DATE'], errors='coerce')
    
    # Convert coverage columns to numeric
    coverage_cols = ['COVID_VACCINE_COV_TOT_A1D', 'COVID_VACCINE_COV_TOT_BOOST', 
                     'COVID_VACCINE_COV_TOT_CPS']
    for col in coverage_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Get latest row per country
    df = df.sort_values('DATE').groupby('COUNTRY').last().reset_index()
    
    return df


def standardize_country_name(name):
    """
    Standardize country names for joining:
    - Convert to uppercase and strip whitespace
    """
    if pd.isna(name):
        return None
    return str(name).upper().strip()


def map_who_region_to_continent(who_region):
    """
    Map WHO region codes to continent names.
    
    Parameters:
    -----------
    who_region : str
        WHO region code (AFR, AMR, EUR, SEAR, WPR, EMR, OTHER)
    
    Returns:
    --------
    str
        Continent name
    """
    if pd.isna(who_region):
        return 'Other'
    
    region_mapping = {
        'AFR': 'Africa',
        'AMR': 'Americas',
        'EUR': 'Europe',
        'SEAR': 'Asia',
        'WPR': 'Asia/Oceania',
        'EMR': 'Middle East/Asia',
        'OTHER': 'Other'
    }
    
    return region_mapping.get(str(who_region).upper(), 'Other')


def prepare_country_level_df(deaths_by_age_df, table_data_df, vaccination_df):
    """
    Merge all dataframes at country level.
    Returns a merged dataframe with all key metrics.
    """
    # Get latest deaths by age group per country
    deaths_latest = deaths_by_age_df.sort_values('date').groupby(['Country', 'Agegroup']).last().reset_index()
    
    # Pivot to get deaths by age group as columns
    deaths_pivot = deaths_latest.pivot_table(
        index='Country',
        columns='Agegroup',
        values='Deaths',
        aggfunc='sum'
    ).reset_index()
    
    # Get country metadata (region, income) from latest row
    country_meta = deaths_by_age_df.sort_values('date').groupby('Country').agg({
        'Who_region': 'first',
        'Wb_income': 'first',
        'Country_code': 'first'
    }).reset_index()
    
    # Merge deaths with metadata
    country_df = country_meta.merge(deaths_pivot, on='Country', how='left')
    
    # Standardize country names for joining with table data
    country_df['country_std'] = country_df['Country'].apply(standardize_country_name)
    table_data_df['country_std'] = table_data_df['country_name'].apply(standardize_country_name)
    
    # Merge with table data (using country names)
    country_df = country_df.merge(
        table_data_df[['country_std', 'cases_cum_per100k', 'deaths_cum_per100k', 
                       'cases_cum_total', 'deaths_cum_total']],
        on='country_std',
        how='left'
    )
    
    # Merge with vaccination data (using country codes - vaccination CSV uses codes, not names)
    # Vaccination CSV COUNTRY column contains country codes (e.g., "GRC", "HUN", "ITA")
    country_df = country_df.merge(
        vaccination_df[['COUNTRY', 'COVID_VACCINE_COV_TOT_A1D', 
                        'COVID_VACCINE_COV_TOT_BOOST', 'COVID_VACCINE_COV_TOT_CPS']],
        left_on='Country_code',
        right_on='COUNTRY',
        how='left'
    )
    
    # Rename vaccination columns
    country_df = country_df.rename(columns={
        'COVID_VACCINE_COV_TOT_A1D': 'cov_tot_a1d',
        'COVID_VACCINE_COV_TOT_BOOST': 'cov_tot_boost',
        'COVID_VACCINE_COV_TOT_CPS': 'cov_tot_cps'
    })
    
    # Add continent column based on WHO region
    country_df['continent'] = country_df['Who_region'].apply(map_who_region_to_continent)
    
    return country_df


def compute_metrics(df):
    """
    Compute derived metrics for economic/workforce risk analysis.
    Adds columns: working_age_deaths, senior_deaths, child_deaths,
    labour_force_mortality_index, vaccination_gap, risk_tier
    """
    df = df.copy()
    
    # Extract deaths by age group (handle missing columns)
    df['working_age_deaths'] = df.get('15_64', 0).fillna(0)
    df['senior_deaths'] = df.get('65+', 0).fillna(0)
    df['child_deaths'] = df.get('0_4', 0).fillna(0)
    
    # Normalize working_age_deaths (0-1 scale)
    max_working_deaths = df['working_age_deaths'].max()
    if max_working_deaths > 0:
        df['normalized_working_age_deaths'] = df['working_age_deaths'] / max_working_deaths
    else:
        df['normalized_working_age_deaths'] = 0
    
    # Normalize cases_per100k (0-1 scale)
    max_cases = df['cases_cum_per100k'].max()
    if max_cases > 0 and pd.notna(max_cases):
        df['normalized_cases_per100k'] = df['cases_cum_per100k'].fillna(0) / max_cases
    else:
        df['normalized_cases_per100k'] = 0
    
    # Labour force mortality index
    df['labour_force_mortality_index'] = (
        0.7 * df['normalized_working_age_deaths'] + 
        0.3 * df['normalized_cases_per100k']
    )
    
    # Vaccination gap (difference from 80% target)
    df['vaccination_gap'] = df['cov_tot_a1d'].fillna(0) - 80
    
    # Risk tiers (tertiles)
    risk_values = df['labour_force_mortality_index'].fillna(0)
    try:
        df['risk_tier'] = pd.qcut(
            risk_values,
            q=3,
            labels=['Low', 'Medium', 'High'],
            duplicates='drop'
        )
        df['risk_tier'] = df['risk_tier'].fillna('Low')
    except ValueError:
        # Fallback to quantile-based categorization if qcut fails
        q33 = risk_values.quantile(0.33)
        q66 = risk_values.quantile(0.66)
        df['risk_tier'] = pd.cut(
            risk_values,
            bins=[-np.inf, q33, q66, np.inf],
            labels=['Low', 'Medium', 'High']
        )
        df['risk_tier'] = df['risk_tier'].fillna('Low')
    
    return df


def plot_time_series_agegroups(df, selected_countries, year_range):
    """
    Plot time-series of deaths by age group focusing on working-age (15-64) vs seniors (65+).
    Shows when and how the labour force was affected during the pandemic.
    """
    # Filter data
    filtered_df = df[
        (df['Country'].isin(selected_countries)) &
        (df['Year'] >= year_range[0]) &
        (df['Year'] <= year_range[1])
    ].copy()
    
    if filtered_df.empty:
        return None
    
    # Aggregate by date and age group
    time_series = filtered_df.groupby(['date', 'Agegroup'])['Deaths'].sum().reset_index()
    
    # Filter to working-age and seniors only (15-64 vs 65+)
    age_groups = ['15_64', '65+']
    time_series = time_series[time_series['Agegroup'].isin(age_groups)]
    
    if time_series.empty:
        return None
    
    # Create plot with custom color mapping
    fig = px.line(
        time_series,
        x='date',
        y='Deaths',
        color='Agegroup',
        title='Deaths Over Time: Working-Age (15-64) vs Seniors (65+)',
        labels={'Deaths': 'Deaths', 'date': 'Date', 'Agegroup': 'Age Group'},
        markers=True,
        color_discrete_map={
            '15_64': HIGHLIGHT_COLOR,  # Vibrant color for working-age
            '65+': '#808080'  # Medium grey for seniors
        }
    )
    
    fig.update_layout(
        hovermode='x unified',
        legend=dict(title='Age Group'),
        height=500,
        yaxis_title='Monthly Deaths'
    )
    
    return fig


def plot_risk_vs_vaccination(df_filtered):
    """
    Plot labour force risk vs vaccination coverage using Plotly scatter.
    This is the #1 most important chart - shows which countries have real economic recovery risk.
    """
    # Filter out rows with missing critical data (risk index and vaccination are required)
    # Continent can be filled with "Other" if missing
    plot_df = df_filtered[
        df_filtered['labour_force_mortality_index'].notna() &
        df_filtered['cov_tot_a1d'].notna()
    ].copy()
    
    if plot_df.empty:
        return None
    
    # Fill missing continents with "Other"
    if 'continent' in plot_df.columns:
        plot_df['continent'] = plot_df['continent'].fillna('Other')
    else:
        plot_df['continent'] = 'Other'
    
    # Use working_age_deaths for size if available, otherwise use a constant
    size_col = 'working_age_deaths' if 'working_age_deaths' in plot_df.columns else None
    
    fig = px.scatter(
        plot_df,
        x='cov_tot_a1d',
        y='labour_force_mortality_index',
        color='continent',
        size=size_col,
        hover_data=['Country', 'working_age_deaths', 'deaths_cum_per100k', 'Wb_income'],
        title='Labour Force Risk vs Vaccination Coverage',
        labels={
            'cov_tot_a1d': 'Vaccination Coverage (A1D %)',
            'labour_force_mortality_index': 'Labour Force Risk Index',
            'continent': 'Continent',
            'working_age_deaths': 'Working-Age Deaths'
        },
        size_max=20
    )
    
    fig.update_layout(
        height=600,
        legend=dict(title='Continent'),
        xaxis_title='Vaccination Coverage (%)',
        yaxis_title='Labour Force Risk Index'
    )
    
    return fig


def plot_risk_map(df, selected_countries):
    """
    Plot world map (choropleth) showing Labour Force Risk Index by country.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Filtered country-level dataframe with labour_force_mortality_index
    selected_countries : list
        List of country names that are selected in the sidebar
    
    Returns:
    --------
    plotly.graph_objects.Figure or None
        Plotly figure if data is available, None otherwise
    """
    # Filter out rows with missing risk index
    plot_df = df[df['labour_force_mortality_index'].notna()].copy()
    
    if plot_df.empty:
        return None
    
    # Create base choropleth map
    fig = px.choropleth(
        plot_df,
        locations='Country',
        locationmode='country names',
        color='labour_force_mortality_index',
        color_continuous_scale=[[0, "#F0F0F0"], [0.5, "#B0C4DE"], [1, HIGHLIGHT_COLOR]],
        hover_name='Country',
        hover_data=['working_age_deaths', 'Wb_income', 'cov_tot_a1d'],
        title='Global Labour Force Risk Index',
        labels={'labour_force_mortality_index': 'Labour Force Risk Index'},
        projection='natural earth'
    )
    
    # Update layout for minimalistic style
    fig.update_layout(
        margin=dict(l=0, r=0, t=40, b=0),
        geo=dict(
            showframe=False,
            showcoastlines=True,
            coastlinecolor='lightgray',
            showland=True,
            landcolor='white',
            bgcolor='rgba(0,0,0,0)'
        ),
        coloraxis_colorbar=dict(
            title=dict(text='Labour Force<br>Risk Index', font=dict(size=12)),
            tickfont=dict(size=10)
        ),
        height=600
    )
    
    return fig


# Main app
def main():
    # Title and Introduction
    st.title("📊 Economic Recovery & Workforce Risk Dashboard")
    st.markdown("---")
    
    st.markdown("""
    ### About This Dashboard
    
    **Role**: Policy Analyst, Ministry of Economy  
    **Stakeholders**: Ministers and Senior Economists  
    
    This dashboard focuses on **economic recovery and labour-force risk** analysis by examining:
    - How COVID-19 has affected different age groups, particularly the working-age population (15–64)
    - The relationship between workforce mortality and economic recovery potential
    - How vaccination coverage and income levels relate to labour force impact
    
    Understanding these patterns helps inform policy decisions on economic recovery strategies,
    social protection programs, and targeted vaccination campaigns.
    """)
    
    st.markdown("---")
    
    # Load data
    with st.spinner("Loading data..."):
        deaths_by_age_df, table_data_df, vaccination_df = load_data()
        
        if deaths_by_age_df is None:
            st.error("Failed to load data files. Please ensure all CSV files are in the project directory.")
            return
        
        # Clean data
        deaths_by_age_clean = clean_deaths_by_age(deaths_by_age_df)
        table_data_clean = clean_table_data(table_data_df)
        vaccination_clean = clean_vaccination_data(vaccination_df)
        
        # Prepare country-level dataframe
        country_df = prepare_country_level_df(
            deaths_by_age_clean,
            table_data_clean,
            vaccination_clean
        )
        
        # Compute metrics
        country_df = compute_metrics(country_df)
    
    # Sidebar filters
    st.sidebar.header("🔍 Filters")
    
    # Country multiselect
    all_countries = sorted(country_df['Country'].dropna().unique().tolist())
    default_countries = ['United States of America', 'United Kingdom', 'Brazil', 'India', 'China']
    # Filter to countries that actually exist
    default_countries = [c for c in default_countries if c in all_countries]
    if not default_countries:
        default_countries = all_countries[:5]
    
    selected_countries = st.sidebar.multiselect(
        "Select Countries",
        options=all_countries,
        default=default_countries
    )
    
    # Income group filter
    income_groups = sorted(country_df['Wb_income'].dropna().unique().tolist())
    selected_income = st.sidebar.selectbox(
        "World Bank Income Group",
        options=['All'] + income_groups,
        index=0
    )
    
    # Year range filter
    available_years = sorted(deaths_by_age_clean['Year'].dropna().unique().tolist())
    if available_years:
        min_year = int(min(available_years))
        max_year = int(max(available_years))
        
        # Handle case where min equals max (only one year available)
        if min_year == max_year:
            # When only one year is available, skip slider and use that year
            st.sidebar.write(f"**Year Range:** {min_year}")
            year_range = (min_year, max_year)
        else:
            year_range = st.sidebar.slider(
                "Year Range",
                min_value=min_year,
                max_value=max_year,
                value=(min_year, max_year)
            )
    else:
        year_range = (2020, 2025)
    
    # Show all vs filtered toggle
    show_all = st.sidebar.toggle("Show All Countries", value=False)
    
    # Apply filters
    df_filtered = country_df.copy()
    
    if not show_all:
        if selected_countries:
            df_filtered = df_filtered[df_filtered['Country'].isin(selected_countries)]
        
        if selected_income != 'All':
            df_filtered = df_filtered[df_filtered['Wb_income'] == selected_income]
    
    # KPI Metrics
    st.header("📈 Key Performance Indicators")
    
    if not df_filtered.empty:
        # Calculate aggregate metrics
        total_working_deaths = df_filtered['working_age_deaths'].sum()
        total_senior_deaths = df_filtered['senior_deaths'].sum()
        avg_deaths_per100k = df_filtered['deaths_cum_per100k'].mean()
        avg_vaccination = df_filtered['cov_tot_a1d'].mean()
        avg_risk_index = df_filtered['labour_force_mortality_index'].mean()
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric(
                "Total Deaths (15–64)",
                f"{int(total_working_deaths):,}",
                help="Total working-age deaths across selected countries"
            )
        
        with col2:
            st.metric(
                "Total Deaths (65+)",
                f"{int(total_senior_deaths):,}",
                help="Total senior deaths across selected countries"
            )
        
        with col3:
            st.metric(
                "Avg Deaths per 100k",
                f"{avg_deaths_per100k:.1f}" if pd.notna(avg_deaths_per100k) else "N/A",
                help="Average cumulative deaths per 100,000 population"
            )
        
        with col4:
            st.metric(
                "Avg Vaccination Coverage (%)",
                f"{avg_vaccination:.1f}%" if pd.notna(avg_vaccination) else "N/A",
                help="Average vaccination coverage (A1D)"
            )
        
        with col5:
            risk_score = avg_risk_index * 100 if pd.notna(avg_risk_index) else 0
            st.metric(
                "Labour Force Risk Index",
                f"{risk_score:.1f}",
                help="Average labour force mortality risk index (0-100 scale)"
            )
    else:
        st.warning("No data available for selected filters.")
    
    st.markdown("---")
    
    # Visualizations
    st.header("📊 Visualizations")
    
    # Risk vs Vaccination scatter - MOST IMPORTANT CHART
    st.subheader("⭐ 1. Labour Force Risk vs Vaccination Coverage")
    st.markdown("""
    **This is the most important chart** - It answers: *"Which countries have real economic recovery risk?"*
    
    This scatter plot reveals the relationship between vaccination coverage and labour force mortality risk.
    - **Countries with high risk** = top of the chart (high labour force mortality index)
    - **Countries with low protection** = left side of the chart (low vaccination coverage)
    - **Countries in upper-left quadrant** = imminent economic crisis, require urgent intervention
    
    **Why this chart matters**: It combines health, labour force, and economic indicators to show 
    which countries need immediate policy intervention to protect economic recovery.
    """)
    
    risk_vacc_fig = plot_risk_vs_vaccination(df_filtered)
    if risk_vacc_fig:
        st.plotly_chart(risk_vacc_fig, use_container_width=True)
    else:
        st.info("Insufficient data to display risk vs vaccination chart.")
    
    st.markdown("---")
    
    # Global Risk Map (Choropleth) - SECOND MOST IMPORTANT
    st.subheader("⭐ 2. Global Map of Labour Force Risk Index")
    st.markdown("""
    **This map shows where economic recovery risk is concentrated geographically.**
    
    - **Grey areas** = low risk
    - **Vibrant colored areas** = high risk (using highlight color)
    
    **What it reveals**: 
    - Regional hotspots where economic recovery is most at risk
    - Continents with highest potential economic setback
    - Immediate country-to-country comparison without reading tables
    
    **Why it's essential**: Provides intuitive visual understanding for ministers and economists, 
    showing risk clusters and geographic patterns.
    """)
    
    try:
        # Use the full filtered dataframe (respects income group and other filters)
        fig_map = plot_risk_map(df_filtered, selected_countries)
        if fig_map is not None:
            st.plotly_chart(fig_map, use_container_width=True)
            st.markdown("""
            - Countries with a higher labour force risk index combine high working-age mortality 
              and significant epidemic exposure.
            - These are priority regions for targeted economic recovery policies and labour market interventions.
            """)
        else:
            st.warning("No data available to display the risk map for the current filters.")
    except Exception as e:
        st.error("Error while generating the risk map.")
        st.exception(e)
    
    st.markdown("---")
    
    # Time-series chart - OPTIONAL TEMPORAL VIEW
    st.subheader("3. Deaths Over Time: Working-Age (15-64) vs Seniors (65+)")
    st.markdown("""
    **This chart shows when and how the labour force was affected during the pandemic.**
    
    - **Working-age (15-64)** = shown in vibrant color (direct labour force impact)
    - **Seniors (65+)** = shown in grey (context for comparison)
    
    **Why it matters**: 
    - Shows the origin of the economic problem (labour force shock)
    - Indicates if a country experienced a "labour shock" during the pandemic
    - Provides insight into recovery timeline based on when labour force was most affected
    """)
    
    if selected_countries:
        time_series_fig = plot_time_series_agegroups(
            deaths_by_age_clean,
            selected_countries,
            year_range
        )
        if time_series_fig:
            st.plotly_chart(time_series_fig, use_container_width=True)
        else:
            st.info("No time-series data available for selected filters.")
    else:
        st.info("Please select at least one country to view the time-series chart.")
    
    st.markdown("---")
    
    # Conclusion and Insights
    st.header("💡 Key Insights & Conclusions")
    
    st.markdown("""
    ### Summary of Findings
    
    Based on the analysis above, three core insights emerge:
    
    1. **Economic Recovery Risk Identification**: The scatter plot (Chart #1) clearly identifies 
       countries in the upper-left quadrant - those with high labour force risk and low vaccination 
       coverage - as requiring immediate economic intervention.
    
    2. **Geographic Risk Clusters**: The global map (Chart #2) reveals regional hotspots where 
       economic recovery is most compromised, showing clear patterns of workforce impact across 
       continents and regions.
    
    3. **Temporal Labour Force Impact**: The time series (Chart #3) shows when countries experienced 
       their most significant labour force shocks, providing context for recovery timelines and 
       the magnitude of economic disruption.
    """)
    
    st.markdown("""
    ### Limitations
    
    - **Missing Data**: Some countries or time periods have incomplete death-by-age data,
      which may affect the accuracy of workforce risk calculations.
    
    - **Aggregation Level**: Data is aggregated at the national level, which may mask
      subnational variations in workforce impact.
    
    - **Vaccination Disaggregation**: Vaccination coverage data may not be disaggregated
      by age group, limiting our ability to assess protection specifically for working-age populations.
    
    - **Temporal Coverage**: Data availability varies by country and time period,
      making cross-country comparisons challenging in some cases.
    
    - **Causal Inference**: The dashboard shows correlations but does not establish causality
      between vaccination, mortality, and economic outcomes.
    """)
    
    st.markdown("""
    ### Recommendations
    
    - **Targeted Vaccination**: Prioritize vaccination campaigns in countries with high
      labour-force risk indices and low coverage to protect economic recovery.
    
    - **Social Protection**: Strengthen social protection programs in countries with
      high working-age mortality to support affected families and maintain economic stability.
    
    - **Data Collection**: Improve data collection and reporting, especially for
      age-disaggregated mortality and vaccination coverage by age group.
    
    - **Regional Strategies**: Develop region-specific economic recovery plans that account
      for different patterns of workforce impact.
    
    - **Monitoring**: Establish ongoing monitoring of labour-force mortality trends to
      inform timely policy adjustments.
    """)
    
    st.markdown("---")
    st.markdown("*Dashboard prepared by: Policy Analysis Unit, Ministry of Economy*")


if __name__ == "__main__":
    main()

