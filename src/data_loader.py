import pandas as pd
from src.db import get_engine


def load_data():

    engine = get_engine()

    try:
        query = """
            SELECT
                p.patient_id,
                p.age,
                p.gender,
                p.weight_kg,
                p.height_m,
                v.heart_rate,
                v.respiratory_rate,
                v.body_temperature,
                v.oxygen_saturation,
                v.systolic_bp,
                v.diastolic_bp,
                r.hrv,
                r.pulse_pressure,
                r.bmi,
                r.map,
                r.risk_category
            FROM patients p
            JOIN vital_signs v
                ON p.patient_id = v.patient_id
            JOIN risk_assessments r
                ON p.patient_id = r.patient_id;
        """

        df = pd.read_sql_query(query, engine)

        print("Data loaded successfully!")
        print("Dataset shape:", df.shape)

        return df

    except Exception as error:
        print("Error loading data:", error)
        return None

    finally:
        engine.dispose()