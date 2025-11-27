import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Donde ayudar en Africa",
    layout="wide",
    initial_sidebar_state="collapsed"
)

VIBRANT_COLOR = "#007AFF"
GRAY_LIGHT = "#D3D3D3"
GRAY_MEDIUM = "#808080"
BACKGROUND_COLOR = "#FFFFFF"
st.markdown("""
<style>
    .block-container {
        padding-top: 1rem;
    }
    .main-header {
        font-size: 3.5rem;
        font-weight: 700;
        color: #1a1a1a;
        margin-bottom: 0.5rem;
        line-height: 1.2;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
        font-weight: 300;
    }
    .kpi-container {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 8px;
        text-align: center;
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 700;
        color: #1a1a1a;
    }
    .kpi-label {
        font-size: 0.9rem;
        color: #666;
        margin-top: 0.5rem;
    }
    .kpi-label-main {
        font-size: 1.1rem;
        font-weight: 600;
        color: #444;
        margin-bottom: 0.25rem;
    }
    .kpi-value-main {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1a1a1a;
    }
    .kpi-subtext {
        font-size: 0.8rem;
        color: #777;
        margin-top: 0.35rem;
    }
    .kpi-delta {
        font-size: 0.8rem;
        color: #28a745;
        margin-top: 0.3rem;
    }
    .kpi-delta-row {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        margin-top: 0.4rem;
        font-size: 0.85rem;
    }
    .kpi-delta-arrow-up {
        width: 0;
        height: 0;
        border-left: 6px solid transparent;
        border-right: 6px solid transparent;
        border-bottom: 10px solid #ff6b6b;
    }
    .kpi-delta-arrow-down {
        width: 0;
        height: 0;
        border-left: 6px solid transparent;
        border-right: 6px solid transparent;
        border-top: 10px solid #ff6b6b;
    }
    .kpi-delta-percent {
        font-weight: 600;
        color: #111827;
    }
    .intro-text {
        font-size: 1.05rem;
        line-height: 1.8;
        color: #333;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_african_data(file_path='WHO-COVID-19-global-table-data.csv'):
    df = pd.read_csv(file_path)
    df_africa = df[df['WHO Region'] == 'Africa'].copy()
    df_africa.columns = df_africa.columns.str.strip()
    
    numeric_cols = [
        'Cases - cumulative total',
        'Cases - cumulative total per 100000 population',
        'Deaths - cumulative total',
        'Deaths - cumulative total per 100000 population'
    ]
    
    for col in numeric_cols:
        if col in df_africa.columns:
            df_africa[col] = pd.to_numeric(df_africa[col], errors='coerce')
    
    rename_dict = {
        'Name': 'Country',
        'Cases - cumulative total': 'cases_total',
        'Deaths - cumulative total': 'deaths_total',
        'Cases - cumulative total per 100000 population': 'cases_per100k',
        'Deaths - cumulative total per 100000 population': 'deaths_per100k'
    }
    
    for old_col, new_col in rename_dict.items():
        if old_col in df_africa.columns:
            df_africa = df_africa.rename(columns={old_col: new_col})
    
    return df_africa


@st.cache_data
def load_daily_african_data(file_path='WHO-COVID-19-global-daily-data.csv'):
    df = pd.read_csv(file_path)
    df_africa = df[df['WHO_region'] == 'AFR'].copy()
    df_africa['Date_reported'] = pd.to_datetime(df_africa['Date_reported'], errors='coerce')
    
    numeric_cols = ['New_cases', 'Cumulative_cases', 'New_deaths', 'Cumulative_deaths']
    for col in numeric_cols:
        if col in df_africa.columns:
            df_africa[col] = pd.to_numeric(df_africa[col], errors='coerce')
    
    df_africa = df_africa[df_africa['Date_reported'].notna()].copy()
    df_africa = df_africa.sort_values('Date_reported')
    
    return df_africa


@st.cache_data
def load_air_routes_data(
    airports_path='openflights_airports.dat',
    routes_path='openflights_routes.dat'
):
    """
    Carga datos globales de aeropuertos y rutas (OpenFlights) y devuelve
    un DataFrame con coordenadas de origen y destino.
    """
    try:
        airports_cols = [
            'AirportID', 'Name', 'City', 'Country', 'IATA', 'ICAO',
            'Latitude', 'Longitude', 'Altitude', 'Timezone', 'DST',
            'Tz', 'Type', 'Source'
        ]
        routes_cols = [
            'Airline', 'AirlineID', 'SourceAirport', 'SourceAirportID',
            'DestAirport', 'DestAirportID', 'Codeshare', 'Stops', 'Equipment'
        ]

        df_airports = pd.read_csv(
            airports_path,
            header=None,
            names=airports_cols
        )
        df_routes = pd.read_csv(
            routes_path,
            header=None,
            names=routes_cols
        )
    except FileNotFoundError:
        return None
    except Exception:
        return None

    # Ensure numeric types for IDs and coordinates
    df_airports['AirportID'] = pd.to_numeric(
        df_airports['AirportID'], errors='coerce'
    )
    df_airports['Latitude'] = pd.to_numeric(
        df_airports['Latitude'], errors='coerce'
    )
    df_airports['Longitude'] = pd.to_numeric(
        df_airports['Longitude'], errors='coerce'
    )

    df_routes['SourceAirportID'] = pd.to_numeric(
        df_routes['SourceAirportID'], errors='coerce'
    )
    df_routes['DestAirportID'] = pd.to_numeric(
        df_routes['DestAirportID'], errors='coerce'
    )

    # Unir rutas con aeropuertos de origen y destino
    routes = df_routes.merge(
        df_airports[['AirportID', 'Country', 'Latitude', 'Longitude']],
        left_on='SourceAirportID',
        right_on='AirportID',
        how='inner'
    ).rename(
        columns={
            'Country': 'Country_src',
            'Latitude': 'Lat_src',
            'Longitude': 'Lon_src'
        }
    )

    routes = routes.merge(
        df_airports[['AirportID', 'Country', 'Latitude', 'Longitude']],
        left_on='DestAirportID',
        right_on='AirportID',
        how='inner'
    ).rename(
        columns={
            'Country': 'Country_dst',
            'Latitude': 'Lat_dst',
            'Longitude': 'Lon_dst'
        }
    )

    # Clean invalid coordinates
    routes = routes[
        routes['Lat_src'].notna()
        & routes['Lon_src'].notna()
        & routes['Lat_dst'].notna()
        & routes['Lon_dst'].notna()
    ]

    return routes[
        ['Country_src', 'Country_dst', 'Lat_src', 'Lon_src', 'Lat_dst', 'Lon_dst']
    ]


def calculate_last_cases_delta(df_daily):
    """
    Calculate how many new cases occurred in the most recent available update.
    """
    if df_daily is None or df_daily.empty:
        return None

    df = df_daily.copy()
    df = df[df['Date_reported'].notna()]
    if df.empty or 'New_cases' not in df.columns:
        return None

    df = df[df['New_cases'].notna()]
    if df.empty:
        return None

    last_date = df['Date_reported'].max()
    df_last = df[df['Date_reported'] == last_date]
    last_delta = df_last['New_cases'].sum()

    return int(last_delta)


@st.cache_data
def calculate_year_cases_and_yoy(df_daily):
    """
    Calculate new cases for the current year and the percentage change
    compared to the previous year.
    """
    if df_daily is None or df_daily.empty:
        return None, None

    df = df_daily.copy()
    df = df[df['Date_reported'].notna()]
    if df.empty:
        return None, None

    df_agg = (
        df.groupby('Date_reported')['Cumulative_cases']
        .sum()
        .reset_index()
    )

    last_date = df_agg['Date_reported'].max()
    current_year = last_date.year
    prev_year = current_year - 1

    start_current = pd.Timestamp(year=current_year, month=1, day=1)
    start_prev = pd.Timestamp(year=prev_year, month=1, day=1)

    current_year_mask = df_agg['Date_reported'].dt.year == current_year
    prev_year_mask = df_agg['Date_reported'].dt.year == prev_year

    last_total_current = (
        df_agg.loc[current_year_mask, 'Cumulative_cases'].max()
        if current_year_mask.any()
        else None
    )
    last_total_prev = (
        df_agg.loc[prev_year_mask, 'Cumulative_cases'].max()
        if prev_year_mask.any()
        else None
    )

    if last_total_current is None:
        return None, None

    total_before_current = df_agg.loc[
        df_agg['Date_reported'] < start_current, 'Cumulative_cases'
    ].max()
    if pd.isna(total_before_current):
        total_before_current = 0

    year_cases_current = last_total_current - total_before_current

    year_cases_prev = None
    if last_total_prev is not None:
        total_before_prev = df_agg.loc[
            df_agg['Date_reported'] < start_prev, 'Cumulative_cases'
        ].max()
        if pd.isna(total_before_prev):
            total_before_prev = 0
        year_cases_prev = last_total_prev - total_before_prev

    yoy = None
    if year_cases_prev is not None and year_cases_prev > 0:
        yoy = (year_cases_current / year_cases_prev - 1) * 100.0

    return int(year_cases_current), yoy


@st.cache_data
def calculate_country_last_wave_delta(
    country_name_en,
    file_path='WHO-COVID-19-global-data.csv'
):
    """
    Calculate how much a country's cumulative cases increased in the most
    recent wave, approximated as the last 12 months.
    """
    if not country_name_en:
        return None

    try:
        df = pd.read_csv(
            file_path,
            parse_dates=['Date_reported'],
            dayfirst=False
        )
    except FileNotFoundError:
        return None
    except Exception:
        return None

    if 'WHO_region' in df.columns:
        df = df[df['WHO_region'] == 'AFRO'].copy()

    df_country = df[df['Country'] == country_name_en].copy()
    if df_country.empty or 'Cumulative_cases' not in df_country.columns:
        return None

    df_country = df_country.sort_values('Date_reported')
    last_date = df_country['Date_reported'].max()
    last_total = df_country.loc[
        df_country['Date_reported'] == last_date,
        'Cumulative_cases'
    ].max()

    lookback_date = last_date - pd.DateOffset(days=365)
    df_before = df_country[df_country['Date_reported'] <= lookback_date]
    base_total = (
        df_before['Cumulative_cases'].max()
        if not df_before.empty
        else 0
    )

    delta = last_total - base_total
    if pd.isna(delta):
        return None

    return int(delta)


def create_risk_categories(df, cases_weight=0.6, deaths_weight=0.4):
    df = df.copy()
    
    max_cases = df['cases_total'].max()
    if max_cases > 0 and pd.notna(max_cases):
        df['normalized_cases'] = df['cases_total'].fillna(0) / max_cases
    else:
        df['normalized_cases'] = 0
    
    max_deaths = df['deaths_total'].max()
    if max_deaths > 0 and pd.notna(max_deaths):
        df['normalized_deaths'] = df['deaths_total'].fillna(0) / max_deaths
    else:
        df['normalized_deaths'] = 0
    
    df['risk_index'] = (
        cases_weight * df['normalized_cases'] + 
        deaths_weight * df['normalized_deaths']
    )
    
    try:
        df['risk_category'] = pd.qcut(
            df['risk_index'].fillna(0),
            q=3,
            labels=['Bajo', 'Medio', 'Alto'],
            duplicates='drop'
        )
        df['risk_category'] = df['risk_category'].fillna('Bajo')
    except ValueError:
        q33 = df['risk_index'].quantile(0.33)
        q66 = df['risk_index'].quantile(0.66)
        df['risk_category'] = pd.cut(
            df['risk_index'].fillna(0),
            bins=[-np.inf, q33, q66, np.inf],
            labels=['Bajo', 'Medio', 'Alto']
        )
        df['risk_category'] = df['risk_category'].fillna('Bajo')
    
    return df


def translate_country_name(country_name):
    country_names_es = {
        'South Africa': 'Sudáfrica',
        'Ethiopia': 'Etiopía',
        'Zambia': 'Zambia',
        'Kenya': 'Kenia',
        'Mauritius': 'Mauricio',
        'Guinea-Bissau': 'Guinea-Bisáu',
        'Niger': 'Níger',
        'Comoros': 'Comoras',
        'Senegal': 'Senegal',
        'Malawi': 'Malaui',
        'Egypt': 'Egipto',
        'Morocco': 'Marruecos',
        'Tunisia': 'Túnez',
        'Algeria': 'Argelia',
        'Ghana': 'Ghana',
        'Nigeria': 'Nigeria',
        'Cameroon': 'Camerún',
        'Angola': 'Angola',
        'Mozambique': 'Mozambique',
        'Madagascar': 'Madagascar',
        'Côte d\'Ivoire': 'Costa de Marfil',
        'Burkina Faso': 'Burkina Faso',
        'Mali': 'Malí',
        'Chad': 'Chad',
        'Sudan': 'Sudán',
        'Tanzania': 'Tanzania',
        'Uganda': 'Uganda',
        'Rwanda': 'Ruanda',
        'Benin': 'Benín',
        'Burundi': 'Burundi',
        'Togo': 'Togo',
        'Sierra Leone': 'Sierra Leona',
        'Libya': 'Libia',
        'Congo': 'Congo',
        'Central African Republic': 'República Centroafricana',
        'Mauritania': 'Mauritania',
        'Eritrea': 'Eritrea',
        'Gambia': 'Gambia',
        'Botswana': 'Botsuana',
        'Namibia': 'Namibia',
        'Gabon': 'Gabón',
        'Lesotho': 'Lesoto',
        'Guinea': 'Guinea',
        'Equatorial Guinea': 'Guinea Ecuatorial',
        'Mauritius': 'Mauricio',
        'Eswatini': 'Esuatini',
        'Djibouti': 'Yibuti',
        'Réunion': 'Reunión',
        'Cabo Verde': 'Cabo Verde',
        'Sao Tome and Principe': 'Santo Tomé y Príncipe',
        'Seychelles': 'Seychelles'
    }
    return country_names_es.get(country_name, country_name)

def calculate_kpis(df):
    total_cases = df['cases_total'].sum()
    total_deaths = df['deaths_total'].sum()
    
    country_max_cases_en = df.loc[df['cases_total'].idxmax(), 'Country'] if not df.empty else 'N/A'
    country_max_cases = translate_country_name(country_max_cases_en) if country_max_cases_en != 'N/A' else 'N/A'
    max_cases_value = df['cases_total'].max()
    
    df_non_zero = df[df['cases_total'] > 0]
    if not df_non_zero.empty:
        country_min_cases_en = df_non_zero.loc[df_non_zero['cases_total'].idxmin(), 'Country']
        country_min_cases = translate_country_name(country_min_cases_en)
        min_cases_value = df_non_zero['cases_total'].min()
    else:
        country_min_cases_en = 'N/A'
        country_min_cases = 'N/A'
        min_cases_value = 0
    
    return {
        'total_cases': total_cases,
        'total_deaths': total_deaths,
        'country_max_cases_en': country_max_cases_en,
        'country_min_cases_en': country_min_cases_en,
        'country_max_cases': country_max_cases,
        'max_cases_value': max_cases_value,
        'country_min_cases': country_min_cases,
        'min_cases_value': min_cases_value
    }


def plot_top10_cases(df):
    df_sorted = df.sort_values('cases_total', ascending=False).head(10).copy()
    
    colors = []
    for i, country in enumerate(df_sorted['Country']):
        if country == 'South Africa':
            colors.append('#9B59B6')
        elif i == 1:
            colors.append(VIBRANT_COLOR)
        else:
            colors.append(GRAY_LIGHT)
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=df_sorted['Country'],
        x=df_sorted['cases_total'],
        orientation='h',
        marker=dict(color=colors),
        text=[f"{val:,.0f}" for val in df_sorted['cases_total']],
        textposition='outside',
        hovertemplate='<b>%{y}</b><br>Cases: %{x:,.0f}<extra></extra>'
    ))
    
    fig.update_layout(
        title={
            'text': 'Top 10 African Countries by Cumulative Cases',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 20, 'color': '#1a1a1a'}
        },
        xaxis_title='Cumulative Cases',
        yaxis_title='',
        height=500,
        showlegend=False,
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(family='Arial', size=12, color='#333'),
        margin=dict(l=150, r=50, t=80, b=50)
    )
    
    fig.update_yaxes(autorange="reversed")
    return fig


def create_cases_categories(df):
    df = df.copy()
    
    def categorize_cases(cases):
        if pd.isna(cases) or cases == 0:
            return '0 - 15,486'
        elif cases <= 15486:
            return '0 - 15,486'
        elif cases <= 400:
            return '15,486 - 400'
        elif cases <= 39553:
            return '401 - 39,553'
        elif cases <= 88524:
            return '39,553 - 88,524'
        elif cases <= 172750:
            return '88,524 - 172,750'
        elif cases <= 600000:
            return '172,750 - 600,000'
        else:
            return '> 600,000'
    
    df['cases_category'] = df['cases_total'].apply(categorize_cases)
    
    category_order = [
        '0 - 15,486',
        '15,486 - 400',
        '401 - 39,553',
        '39,553 - 88,524',
        '88,524 - 172,750',
        '172,750 - 600,000',
        '> 600,000'
    ]
    df['cases_category'] = pd.Categorical(df['cases_category'], categories=category_order, ordered=True)
    
    return df


def plot_risk_choropleth(df, show_routes=True):
    df = create_cases_categories(df)
    df_map = df[df['cases_total'].notna() & (df['cases_total'] >= 0)].copy()
    
    if df_map.empty:
        return None
    
    color_map = {
        '0 - 15,486': '#D3D3D3',  # gris claro
        '15,486 - 400': '#E5B6B6',
        '401 - 39,553': '#F09999',
        '39,553 - 88,524': '#F57D7D',
        '88,524 - 172,750': '#FA6262',
        '172,750 - 600,000': '#FF4747',
        '> 600,000': '#FF0000'    # rojo intenso
    }
    
    fig = px.choropleth(
        df_map,
        locations='Country',
        locationmode='country names',
        color='cases_category',
        category_orders={'cases_category': [
            '0 - 15,486',
            '15,486 - 400',
            '401 - 39,553',
            '39,553 - 88,524',
            '88,524 - 172,750',
            '172,750 - 600,000',
            '> 600,000'
        ]},
        color_discrete_map=color_map,
        hover_name='Country',
        hover_data={
            'cases_total': ':,.0f',
            'deaths_total': ':,.0f',
            'cases_category': True,
            'risk_category': True
        },
        labels={'cases_category': 'Case Range'},
        projection='natural earth'
    )

    if show_routes:
        routes = load_air_routes_data()
        if routes is not None:
            african_countries = set(df_map['Country'].unique())

            routes_africa = routes[
                routes['Country_src'].isin(african_countries)
                | routes['Country_dst'].isin(african_countries)
            ].copy()

            max_routes = 2000
            if len(routes_africa) > max_routes:
                routes_africa = routes_africa.sample(
                    n=max_routes, random_state=42
                )

            for _, row in routes_africa.iterrows():
                fig.add_trace(
                    go.Scattergeo(
                        lon=[row['Lon_src'], row['Lon_dst']],
                        lat=[row['Lat_src'], row['Lat_dst']],
                        mode='lines',
                        line=dict(
                            width=0.7,
                            color='rgba(0, 0, 0, 0.25)',
                            dash='dot'
                        ),
                        hoverinfo='skip',
                        showlegend=False
                    )
                )

    fig.update_layout(
        title={
            'text': 'COVID-19 Case Map in Africa',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 20, 'color': '#1a1a1a'}
        },
        geo=dict(
            scope='africa',
            showframe=False,
            showcoastlines=True,
            coastlinecolor='lightgray',
            showland=True,
            landcolor='#f5f5f5',
            bgcolor='white',
            projection=dict(
                type='mercator',
                scale=1.16
            ),
            center=dict(lat=0, lon=20),
            lonaxis=dict(range=[-100, 80]),
            lataxis=dict(range=[-40, 40])
        ),
        showlegend=True,
        legend=dict(
            title=dict(text='Rango de Casos', font=dict(size=12)),
            font=dict(size=10),
            yanchor='middle',
            y=0.5,
            x=1.02
        ),
        height=620,
        margin=dict(l=0, r=0, t=80, b=0),
        plot_bgcolor='white',
        paper_bgcolor='white'
    )

    return fig


def plot_cumulative_cases_evolution():
    df = pd.read_csv(
        'WHO-COVID-19-global-data.csv',
        parse_dates=['Date_reported'],
        dayfirst=False
    )

    if 'WHO_region' in df.columns:
        df = df[df['WHO_region'] == 'AFRO'].copy()

    african_countries = [
        'South Africa', 'Ethiopia', 'Zambia', 'Kenya', 'Mauritius',
        'Guinea-Bissau', 'Niger', 'Comoros', 'Senegal', 'Malawi'
    ]

    fig = go.Figure()

    country_series = []
    for country_name in african_countries:
        df_country = df[df['Country'] == country_name].copy()
        if df_country.empty:
            continue
        df_country = df_country.sort_values('Date_reported')
        final_cases = df_country['Cumulative_cases'].max()
        country_series.append((country_name, df_country, final_cases))

    if not country_series:
        return fig

    max_final_cases = max(
        (cases for _, _, cases in country_series if pd.notna(cases)),
        default=1
    )
    min_date = min(df_country['Date_reported'].min() for _, df_country, _ in country_series)
    max_date = max(df_country['Date_reported'].max() for _, df_country, _ in country_series)

    gray_rgb = np.array([211, 211, 211], dtype=float)  # #D3D3D3
    red_rgb = np.array([255, 0, 0], dtype=float)       # #FF0000

    for country_name, df_country, final_cases in country_series:
        if max_final_cases > 0 and pd.notna(final_cases):
            severity = float(final_cases) / float(max_final_cases)
        else:
            severity = 0.0

        rgb = gray_rgb + severity * (red_rgb - gray_rgb)
        rgb = np.clip(rgb.astype(int), 0, 255)
        color = f'rgb({rgb[0]},{rgb[1]},{rgb[2]})'

        country_name_es = translate_country_name(country_name)

        text_labels = [""] * len(df_country)
        if len(text_labels) > 0:
            text_labels[-1] = country_name_es

        fig.add_trace(go.Scatter(
            x=df_country['Date_reported'],
            y=df_country['Cumulative_cases'],
            mode='lines+markers+text',
            name=country_name_es,
            line=dict(width=6, color=color),
            marker=dict(size=4),
            text=text_labels,
            textposition='top left',
            textfont=dict(size=9, color=color),
            hovertemplate=f'<b>{country_name_es}</b><br>' +
                         'Date: %{x}<br>' +
                         'Cumulative cases: %{y:,.0f}<extra></extra>'
        ))

    fig.update_layout(
        title={
            'text': 'Increase of cumulative cases in African countries over time',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 22, 'color': '#1a1a1a'}
        },
        xaxis_title='Date',
        yaxis_title='Cumulative cases',
        height=650,
        hovermode='x unified',
        showlegend=False,
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(family='Arial', size=12, color='#333'),
        margin=dict(l=40, r=40, t=90, b=60)
    )

    fig.update_xaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor='rgba(0,0,0,0.1)',
        range=[min_date, max_date + pd.DateOffset(days=365)],
        automargin=True
    )
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(0,0,0,0.1)')

    return fig


def main():
    st.markdown('<h1 class="main-header">Where to Help in Africa?</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">'
        'This dashboard provides a data-driven overview of COVID-19 impact across African countries. '
        'Visualizations highlight trends in cumulative and annual cases, allowing you to identify where help is most needed. '
        'Actionable insights can be drawn by reviewing country rankings, risk levels, and recent outbreak waves to better target aid or interventions.'
        '</div>',
        unsafe_allow_html=True
    )
    with st.spinner("Loading data..."):
        df_africa = load_african_data()
        df_africa = create_risk_categories(df_africa)
        kpis = calculate_kpis(df_africa)
        df_daily = load_daily_african_data()
    
    year_cases_current, year_yoy = calculate_year_cases_and_yoy(df_daily)
    delta_max_country = calculate_country_last_wave_delta(
        kpis.get('country_max_cases_en')
    )
    delta_min_country = calculate_country_last_wave_delta(
        kpis.get('country_min_cases_en')
    )
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if year_cases_current is not None:
            year_cases_text = f"{year_cases_current:,.0f}"
            subtext_html = f'<div class="kpi-subtext">Cumulative cases this year: {year_cases_text}</div>'
        else:
            subtext_html = ""

        if year_yoy is not None:
            direction_class = (
                "kpi-delta-arrow-up" if year_yoy >= 0 else "kpi-delta-arrow-down"
            )
            sign = "+" if year_yoy >= 0 else ""
            percent_text = f"{sign}{year_yoy:.0f}%"
            kpi_total_cases_delta_html = (
                f'<div class="kpi-delta-row">'
                f'<span class="{direction_class}"></span>'
                f'<span class="kpi-delta-percent">{percent_text}</span>'
                f'<span class="kpi-subtext">vs previous year</span>'
                f'</div>'
            )
        else:
            kpi_total_cases_delta_html = ""

        st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-label-main">Total Cumulative Cases</div>
            <div class="kpi-value-main">{kpis['total_cases']:,.0f}</div>
            {subtext_html}
            {kpi_total_cases_delta_html}
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        if delta_max_country is not None:
            delta_sign = "+" if delta_max_country >= 0 else ""
            delta_text = f"{delta_sign}{delta_max_country:,.0f} casos"
            delta_max_html = (
                '<div class="kpi-delta-row">'
                '<span class="kpi-delta-arrow-up"></span>'
                f'<span class="kpi-delta-percent" style="color:#B00020;">{delta_text}</span>'
                '<span class="kpi-subtext">since the last wave (~last year)</span>'
                '</div>'
            )
        else:
            delta_max_html = ""

        st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-label-main" style="color:#CC0000;">Country with Most Cases</div>
            <div class="kpi-value-main" style="color:#CC0000;">{kpis['country_max_cases']}</div>
            <div class="kpi-subtext">Cumulative cases: {kpis['max_cases_value']:,.0f}</div>
            {delta_max_html}
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        if delta_min_country is not None:
            delta_sign_min = "+" if delta_min_country >= 0 else ""
            delta_text_min = f"{delta_sign_min}{delta_min_country:,.0f} cases"
            delta_min_html = (
                '<div class="kpi-delta-row">'
                '<span class="kpi-delta-arrow-up" style="border-bottom-color:#5FA8FF;"></span>'
                f'<span class="kpi-delta-percent" style="color:#1D4ED8;">{delta_text_min}</span>'
                '<span class="kpi-subtext">since the last wave (~last year)</span>'
                '</div>'
            )
        else:
            delta_min_html = ""

        st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-label-main" style="color:#5FA8FF;">Country with Fewest Cases</div>
            <div class="kpi-value-main" style="color:#5FA8FF;">{kpis['country_min_cases']}</div>
            <div class="kpi-subtext">Cumulative cases: {kpis['min_cases_value']:,.0f}</div>
            {delta_min_html}
        </div>
        """, unsafe_allow_html=True)
    

    col_left, col_right = st.columns([0.35, 0.65])

    with col_left:
        st.markdown("## Timeline of cumulative cases")


        fig_evolution = plot_cumulative_cases_evolution()
        st.plotly_chart(fig_evolution, use_container_width=True)
        st.markdown("""
        <div style="margin-top: 1rem; padding: 1rem; background-color: #f8f9fa; border-radius: 8px;">
        <p style="margin: 0; color: #666; font-size: 0.9rem;">
            <strong>Note:</strong> This chart shows the temporal evolution of cumulative COVID-19 cases 
        for a fixed set of African countries (South Africa, Ethiopia, Zambia, Kenya, Mauritius, 
        Guinea-Bissau, Niger, Comoros, Senegal, and Malawi) over time.
        </p>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.markdown("## COVID-19 Risk Map")

        show_routes = st.toggle(
            "Show flights lines",
            value=True,
            help="Toggle the airport conections lines"
        )

        fig_map = plot_risk_choropleth(df_africa, show_routes=show_routes)
        if fig_map:
            st.plotly_chart(fig_map, use_container_width=True)
            st.markdown("""
            <div style="margin-top: 1rem; padding: 1rem; background-color: #f8f9fa; border-radius: 8px;">
            <p style="margin: 0; color: #666; font-size: 0.9rem;">
            <strong>Note:</strong> This map shows discrete categories of cumulative COVID-19 cases by country, 
            grouped into the same case ranges, with a color scale that goes from light gray (fewer cases) to bright red (more cases).
            </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("There is not enough data to create the risk map.")
    
    st.markdown("---")
    
    st.markdown(
        """
        **Role and stakeholders.** This dashboard is designed from the perspective of a data analyst supporting 
        public-health agencies, NGOs and donors who need a fast situational picture of COVID‑19 in Africa. 
        It serves decision makers who must prioritize resources across countries and understand where health systems 
        may be under the greatest pressure.

        **Main story.** At a glance, the KPIs quantify the overall burden of COVID‑19 and highlight the countries with 
        the highest and lowest cumulative case counts, including how much these have grown in the latest wave. 
        The timeline charts reveal how outbreaks unfolded over time in key countries, while the risk map shows the 
        geographic distribution of cumulative cases and, optionally, how air travel connectivity may have influenced spread. 
        Together, these views demonstrate clear, technically robust use of Python visualization libraries 
        (Streamlit layout components, Plotly Express choropleths and Plotly Graph Objects line charts) to tell a coherent, 
        data driven story about COVID‑19 in Africa.
        """,
        unsafe_allow_html=False,
    )
    
    st.markdown("""
    <div style="text-align: center; padding: 2rem 0; color: #999; font-size: 0.85rem;">
    <p>Primary epidemiological data source: World Health Organization (WHO)</p>
    <p>Airports and flight routes data source: OpenFlights open data project (https://openflights.org/data.html)</p>
    <p>Last update: Cumulative data up to the most recent available date</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

