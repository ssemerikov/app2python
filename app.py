"""Air Quality Monitoring Dashboard.

Interactive Dash application for monitoring air quality
across Ukrainian cities with ML-powered forecasting.

Thesis: "Development of an Information System for Air Quality Monitoring"
"""

import os
from datetime import datetime

import dash
from dash import html, dcc, Input, Output, State, callback, ctx
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from engine import (
    AirQualityAPI,
    DataCache,
    ForecastEngine,
    parse_anekdoty,
    CITIES,
    DISTRICTS,
    CITY_NAMES,
    DEFAULT_CITY,
)

# ── App setup ───────────────────────────────────────────────────────────────

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    title="Моніторинг якості повітря України",
)
server = app.server

api = AirQualityAPI()
cache = DataCache()
forecaster = ForecastEngine()

# ── Sidebar ─────────────────────────────────────────────────────────────────

SIDEBAR = dbc.Col([
    html.H4("Моніторинг повітря", className="mb-3"),
    html.Label("Оберіть місто:"),
    dcc.Dropdown(
        id="city-dropdown",
        options=[{"label": c, "value": c} for c in CITY_NAMES],
        value=DEFAULT_CITY,
        clearable=False,
    ),
    html.Br(),
    dbc.Button("Кривий Ріг", id="btn-kryvyi-rih", color="primary",
               className="w-100 mb-2"),
    html.Div(id="last-update", className="text-muted small mt-3"),
    html.Br(),
    dbc.Button("Оновити дані", id="btn-refresh", color="outline-success",
               className="w-100"),
    html.Hr(),
    html.Div(id="sidebar-status"),
], width=3, className="bg-light p-3", style={"minHeight": "100vh"})

# ── Tabs ────────────────────────────────────────────────────────────────────

TABS = dbc.Tabs([
    dbc.Tab(label="Огляд", tab_id="tab-overview"),
    dbc.Tab(label="Деталі", tab_id="tab-details"),
    dbc.Tab(label="Історія", tab_id="tab-history"),
    dbc.Tab(label="Прогноз", tab_id="tab-forecast"),
    dbc.Tab(label="Карта", tab_id="tab-map"),
], id="tabs", active_tab="tab-overview")

# ── Footer ──────────────────────────────────────────────────────────────────

FOOTER = html.Footer([
    html.Hr(),
    html.P(id="anekdot-text", className="text-center text-muted fst-italic"),
], className="mt-4")

# ── Layout ──────────────────────────────────────────────────────────────────

app.layout = dbc.Container([
    dbc.Row([
        SIDEBAR,
        dbc.Col([
            html.H2("Система моніторингу якості повітря",
                    className="mt-3 mb-3 text-center"),
            TABS,
            html.Div(id="tab-content", className="mt-3"),
            FOOTER,
        ], width=9),
    ]),
], fluid=True)


# ── Health check ────────────────────────────────────────────────────────────

@server.route("/health")
def health():
    return "OK", 200


# ── Callbacks ───────────────────────────────────────────────────────────────

@callback(
    Output("city-dropdown", "value"),
    Input("btn-kryvyi-rih", "n_clicks"),
    prevent_initial_call=True,
)
def select_default_city(_):
    return DEFAULT_CITY


@callback(
    Output("tab-content", "children"),
    Output("last-update", "children"),
    Output("anekdot-text", "children"),
    Output("sidebar-status", "children"),
    Input("city-dropdown", "value"),
    Input("tabs", "active_tab"),
    Input("btn-refresh", "n_clicks"),
)
def render_content(city, active_tab, _refresh):
    if not city:
        city = DEFAULT_CITY

    # Load data (cached or fresh; force-fetch on refresh button)
    triggered = ctx.triggered_id
    force_refresh = (triggered == "btn-refresh")
    data = None if force_refresh else cache.get(city)
    if data is None:
        data = api.merge_data(city)
        cache.put(city, data)

    last_update = datetime.fromtimestamp(data["timestamp"]).strftime(
        "%d.%m.%Y %H:%M:%S"
    )
    update_text = f"Оновлено: {last_update}"
    joke = parse_anekdoty()

    # Status badge
    aqi = data.get("aqi_owm") or data.get("aqi_waqi")
    aqi_levels = {
        1: ("Добре", "success"),
        2: ("Помірно", "warning"),
        3: ("Шкідливо для чутливих", "warning"),
        4: ("Шкідливо", "danger"),
        5: ("Дуже шкідливо", "danger"),
    }
    if aqi and aqi in aqi_levels:
        status_text, status_color = aqi_levels[aqi]
    else:
        status_text, status_color = "Немає даних", "secondary"

    status_badge = dbc.Badge(
        f"Статус: {status_text}", color=status_color, className="p-2"
    )

    # Render active tab
    if active_tab == "tab-overview":
        content = _render_overview(data, city)
    elif active_tab == "tab-details":
        content = _render_details(data)
    elif active_tab == "tab-history":
        content = _render_history(city)
    elif active_tab == "tab-forecast":
        content = _render_forecast(city, data)
    elif active_tab == "tab-map":
        content = _render_map(city)
    else:
        content = html.P("Вкладка не знайдена")

    return content, update_text, joke, status_badge


# ── Tab renderers ───────────────────────────────────────────────────────────

def _render_overview(data, city):
    """Current air quality indicators as color-coded cards."""
    indicators = [
        ("PM2.5", data.get("pm2_5"), "мкг/м³", "primary"),
        ("PM10", data.get("pm10"), "мкг/м³", "primary"),
        ("NO₂", data.get("no2"), "мкг/м³", "info"),
        ("SO₂", data.get("so2"), "мкг/м³", "info"),
        ("O₃", data.get("o3"), "мкг/м³", "success"),
        ("CO", data.get("co"), "мкг/м³", "warning"),
    ]

    cards = []
    for name, value, unit, color in indicators:
        val_str = f"{value:.1f}" if isinstance(value, (int, float)) else "—"
        card = dbc.Col(dbc.Card([
            dbc.CardHeader(name, className="text-center fw-bold"),
            dbc.CardBody(html.H3(val_str, className="text-center")),
            dbc.CardFooter(unit, className="text-center text-muted small"),
        ], color=color, outline=True), width=2)
        cards.append(card)

    return html.Div([
        html.H4(f"Поточний стан: {city}"),
        html.Br(),
        dbc.Row(cards, className="mb-4"),
        html.P(
            f"Час вимірювання: "
            f"{datetime.fromtimestamp(data['timestamp']).strftime('%d.%m.%Y %H:%M:%S')}",
            className="text-muted",
        ),
    ])


def _render_details(data):
    """Full indicator table with bar chart comparison."""
    rows = []
    fields = [
        ("AQI (OWM)", data.get("aqi_owm")),
        ("PM2.5 (OWM)", data.get("pm2_5")),
        ("PM10 (OWM)", data.get("pm10")),
        ("NO₂ (OWM)", data.get("no2")),
        ("SO₂ (OWM)", data.get("so2")),
        ("O₃ (OWM)", data.get("o3")),
        ("CO (OWM)", data.get("co")),
        ("NH₃ (OWM)", data.get("nh3")),
        ("AQI (WAQI)", data.get("aqi_waqi")),
        ("PM2.5 (WAQI)", data.get("pm2_5_waqi")),
        ("PM10 (WAQI)", data.get("pm10_waqi")),
        ("Температура (WAQI)", data.get("temp")),
        ("Вологість (WAQI)", data.get("humidity")),
    ]
    for label, val in fields:
        if val is not None:
            rows.append({"Показник": label, "Значення": val})

    if not rows:
        return dbc.Alert(
            "Немає даних із жодного джерела. Перевірте API-ключі.",
            color="warning",
        )

    df = pd.DataFrame(rows)
    table = dbc.Table.from_dataframe(
        df, striped=True, bordered=True, hover=True, size="sm"
    )

    # Bar chart of core pollutants from OWM
    chart_fields = [
        ("PM2.5 (OWM)", data.get("pm2_5")),
        ("PM10 (OWM)", data.get("pm10")),
        ("NO₂ (OWM)", data.get("no2")),
        ("SO₂ (OWM)", data.get("so2")),
        ("O₃ (OWM)", data.get("o3")),
        ("CO (OWM)", data.get("co")),
    ]
    chart_data = [(n, v) for n, v in chart_fields if v is not None]
    if chart_data:
        fig = px.bar(
            x=[n for n, _ in chart_data],
            y=[v for _, v in chart_data],
            labels={"x": "Показник", "y": "мкг/м³"},
            title="Основні показники забруднення повітря",
        )
    else:
        fig = go.Figure()

    return html.Div([
        html.H4("Детальні показники"),
        table,
        html.Br(),
        dcc.Graph(figure=fig),
    ])


def _render_history(city):
    """30-day AQI and PM2.5 history charts with trend lines."""
    history = cache.export_history(city, days=30)

    if not history:
        return dbc.Alert(
            "Немає історичних даних. Дані накопичуються з часом.",
            color="info",
        )

    timestamps = [datetime.fromtimestamp(ts) for ts, _ in history]

    aqi_vals = []
    pm_vals = []
    for _, d in history:
        aqi = d.get("aqi_owm") or d.get("aqi_waqi")
        aqi_vals.append(aqi)
        pm = d.get("pm2_5") or d.get("pm2_5_waqi")
        pm_vals.append(pm)

    # AQI chart
    fig_aqi = go.Figure()
    fig_aqi.add_trace(go.Scatter(
        x=timestamps, y=aqi_vals, mode="lines+markers",
        name="AQI", line=dict(color="#dc3545"),
    ))
    if len(aqi_vals) >= 6:
        rolling = pd.Series(aqi_vals).rolling(6).mean()
        fig_aqi.add_trace(go.Scatter(
            x=timestamps, y=rolling, mode="lines",
            name="Тренд (ковзне)", line=dict(color="#6c0000", dash="dash"),
        ))
    fig_aqi.update_layout(
        title="Історія AQI (30 днів)",
        xaxis_title="Дата", yaxis_title="AQI",
        hovermode="x",
    )

    # PM2.5 chart
    fig_pm = go.Figure()
    fig_pm.add_trace(go.Scatter(
        x=timestamps, y=pm_vals, mode="lines+markers",
        name="PM2.5", line=dict(color="#0d6efd"),
    ))
    if len(pm_vals) >= 6:
        rolling = pd.Series(pm_vals).rolling(6).mean()
        fig_pm.add_trace(go.Scatter(
            x=timestamps, y=rolling, mode="lines",
            name="Тренд (ковзне)", line=dict(color="#00008b", dash="dash"),
        ))
    fig_pm.update_layout(
        title="Історія PM2.5 (30 днів)",
        xaxis_title="Дата", yaxis_title="PM2.5 (мкг/м³)",
        hovermode="x",
    )

    return html.Div([
        html.H4(f"Історія якості повітря: {city}"),
        dcc.Graph(figure=fig_aqi),
        dcc.Graph(figure=fig_pm),
    ])


def _render_forecast(city, current_data):
    """Prophet ML forecast vs OpenWeatherMap forecast with MAE comparison."""
    lat, lon = CITIES.get(city, (47.9101, 33.3934))

    # Train Prophet on local history
    history = cache.export_history(city, days=30)
    model = forecaster.train_prophet(history)
    prophet_fc = forecaster.predict_48h(model)

    # Get OWM forecast
    owm_fc = api.fetch_openweathermap_forecast(lat, lon)

    # Compare
    comparison = forecaster.compare_with_owm(prophet_fc, owm_fc)

    # --- Forecast chart ---
    fig = go.Figure()

    if prophet_fc is not None:
        fig.add_trace(go.Scatter(
            x=prophet_fc["ds"], y=prophet_fc["yhat"],
            mode="lines+markers", name="Prophet (48 год)",
            line=dict(color="#198754"),
        ))
        fig.add_trace(go.Scatter(
            x=prophet_fc["ds"], y=prophet_fc["yhat_upper"],
            mode="lines", name="Prophet (верхня межа)",
            line=dict(width=0), showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=prophet_fc["ds"], y=prophet_fc["yhat_lower"],
            mode="lines", name="Prophet (нижня межа)",
            line=dict(width=0),
            fillcolor="rgba(25,135,84,0.15)", fill="tonexty",
            showlegend=False,
        ))

    if owm_fc:
        owm_times = [datetime.fromtimestamp(f["dt"]) for f in owm_fc]
        owm_pm = [f["pm2_5"] for f in owm_fc]
        fig.add_trace(go.Scatter(
            x=owm_times, y=owm_pm,
            mode="lines+markers", name="OpenWeatherMap (5 днів)",
            line=dict(color="#0d6efd"),
        ))

    fig.update_layout(
        title=f"Прогноз PM2.5: {city}",
        xaxis_title="Дата",
        yaxis_title="PM2.5 (мкг/м³)",
        hovermode="x",
    )

    # --- MAE bar ---
    mae_val = comparison.get("mae")
    mae_points = comparison.get("points", 0)
    if mae_val is not None:
        fig_mae = go.Figure(go.Bar(
            x=["Prophet vs OWM"],
            y=[mae_val],
            text=[f"MAE = {mae_val} мкг/м³ ({mae_points} точ.)"],
            textposition="auto",
            marker_color="#6f42c1",
        ))
        fig_mae.update_layout(
            title="Похибка прогнозу (MAE)", yaxis_title="мкг/м³"
        )
    else:
        fig_mae = go.Figure()
        fig_mae.update_layout(title="Недостатньо даних для порівняння")

    # --- Next-day table ---
    if prophet_fc is not None and len(prophet_fc) >= 24:
        tomorrow = prophet_fc.iloc[23]
        forecast_table = dbc.Table([
            html.Thead(html.Tr([
                html.Th("Показник"), html.Th("Прогноз на завтра")
            ])),
            html.Tbody([
                html.Tr([html.Td("PM2.5 (Prophet)"),
                         html.Td(f"{tomorrow['yhat']:.1f} мкг/м³")]),
                html.Tr([html.Td("Мін (95% CI)"),
                         html.Td(f"{tomorrow['yhat_lower']:.1f} мкг/м³")]),
                html.Tr([html.Td("Макс (95% CI)"),
                         html.Td(f"{tomorrow['yhat_upper']:.1f} мкг/м³")]),
            ])
        ], bordered=True, size="sm")
    else:
        forecast_table = dbc.Alert(
            "Недостатньо даних для прогнозу (потрібно ≥48 точок історії). "
            "Дані накопичуються автоматично.",
            color="info",
        )

    return html.Div([
        html.H4(f"Прогноз якості повітря: {city}"),
        dcc.Graph(figure=fig),
        html.Br(),
        html.H5("Точність моделі"),
        dcc.Graph(figure=fig_mae),
        html.Br(),
        html.H5("Прогноз на завтра"),
        forecast_table,
    ])


def _render_map(selected_city):
    """Interactive Ukraine map with city markers and district zoom."""
    city_data = []
    for name, (lat, lon) in CITIES.items():
        d = cache.get(name)
        if d is None:
            d = api.merge_data(name)
            cache.put(name, d)
        aqi = d.get("aqi_owm") or d.get("aqi_waqi")
        aqi_text = f"AQI: {aqi}" if aqi else "немає даних"
        city_data.append({
            "city": name, "lat": lat, "lon": lon,
            "aqi": aqi,
            "hover": f"{name}: {aqi_text}",
        })

    df = pd.DataFrame(city_data)
    df["size"] = [18 if c == selected_city else 9 for c in df["city"]]
    df["color"] = ["red" if c == selected_city else "royalblue"
                   for c in df["city"]]

    fig = go.Figure()

    # All city markers
    for _, row in df.iterrows():
        fig.add_trace(go.Scattermapbox(
            lat=[row["lat"]], lon=[row["lon"]],
            mode="markers+text",
            marker=dict(size=row["size"], color=row["color"], opacity=0.85),
            text=row["city"],
            textposition="top center",
            textfont=dict(size=10),
            name=row["city"],
            hovertemplate=row["hover"],
            showlegend=False,
        ))

    # District markers when Kryvyi Rih selected
    if selected_city == "Кривий Ріг":
        for dist_name, (dlat, dlon) in DISTRICTS.items():
            fig.add_trace(go.Scattermapbox(
                lat=[dlat], lon=[dlon],
                mode="markers+text",
                marker=dict(size=8, color="orange", opacity=0.7),
                text=dist_name,
                textposition="bottom center",
                textfont=dict(size=8, color="darkorange"),
                hovertemplate=f"<b>{dist_name}</b> район<br>Кривий Ріг",
                showlegend=False,
            ))

    # Center on selected city
    sel = CITIES.get(selected_city, CITIES[DEFAULT_CITY])
    zoom = 11 if selected_city == "Кривий Ріг" else 6

    fig.update_layout(
        mapbox=dict(
            style="open-street-map",
            center=dict(lat=sel[0], lon=sel[1]),
            zoom=zoom,
        ),
        margin={"r": 0, "t": 30, "l": 0, "b": 0},
        height=600,
    )

    return html.Div([
        html.H4("Карта якості повітря України"),
        html.P(
            f"Поточне місто: {selected_city}. "
            "Використовуйте список у бічній панелі для вибору.",
            className="text-muted",
        ),
        dcc.Graph(figure=fig),
    ])


# ── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8050)),
    )
