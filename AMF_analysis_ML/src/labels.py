from __future__ import annotations


RESPONSE_LABELS = {
    "AMF_AMF": "AMF Hill-q1 diversity",
    "amf_cwm_bai_log_reads": "BAI trait metric",
    "amf_log_prop_cultured": "Cultured",
    "amf_prop_reads_cultured": "Culturable AMF read proportion",
    "amf_prop_reads_strong_edaphophilic": "Edaphophilic",
    "amf_prop_reads_strong_rhizophilic": "Rhizophilic",
    "nlfa_16_1w5": "Biomass (NLFA)",
    "plfa_s16_1w5": "Biomass (PLFA)",
}

FEATURE_LABELS = {
    "alpha": "Alpha diversity",
    "dark": "Dark diversity",
    "pool": "Species pool",
    "compl": "Completeness",
    "N_pct": "Soil N",
    "C_pct": "Soil C",
    "pH_KCl": "Soil pH",
    "P_Mehlich3_mg_100g": "Soil P",
    "K_Mehlich3_mg_100g": "Soil K",
    "hfp.300": "Human footprint",
    "bio1now.100": "Temperature",
    "bio12now.100": "Precipitation",
    "ITS_soil_saprotroph": "Soil saprotrophs",
    "ITS_plant_pathogen": "Plant pathogens",
    "ITS_ectomycorrhizal": "Ectomycorrhizal fungi",
}

PREDICTOR_SET_LABELS = {
    "env_only": "Environment only",
    "baseline_only": "Environment + ITS",
    "alpha": "Alpha diversity",
    "dark": "Dark diversity",
    "alpha__dark": "Alpha + dark diversity",
    "pool": "Species pool",
    "completeness": "Completeness",
    "pool__completeness": "Species pool + completeness",
}


def display_response(name: str) -> str:
    return RESPONSE_LABELS.get(str(name), str(name))


def display_feature(name: str) -> str:
    return FEATURE_LABELS.get(str(name), RESPONSE_LABELS.get(str(name), str(name)))


def display_predictor_set(name: str) -> str:
    return PREDICTOR_SET_LABELS.get(str(name), str(name).replace("__", " + ").replace("_", " "))


def display_label(name: str) -> str:
    name = str(name)
    if name in RESPONSE_LABELS:
        return RESPONSE_LABELS[name]
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name in PREDICTOR_SET_LABELS:
        return PREDICTOR_SET_LABELS[name]
    return name


def display_model_label(response: str, predictor_set: str) -> str:
    return f"{display_response(response)} ({display_predictor_set(predictor_set)})"
