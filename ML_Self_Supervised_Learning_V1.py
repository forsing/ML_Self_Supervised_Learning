# ML_Self_Supervised_Learning 
# Self-Supervised Learning (SSL) 



# ======================================================================
# ML_Self_Supervised_Learning_V1.py
# ======================================================================
#
# Representation Learning & Modern AI
#
# Self-Supervised Learning
# Deterministic Masked Set Reconstruction
# Deep Sets Encoder
# Multi-View Representation Learning
# Predictive Fine-Tuning
# Mixture of Fixed-Cardinality Distributions
# Exact Branch and Bound MAP
#
# Loto 7/39
#
# Python 3.11.13
# Apple M1 Pro | 16 GB RAM
#
# ======================================================================
#
# OSNOVNA IDEJA
#
# FAZA 1 - SELF-SUPERVISED PRETRAINING
#
# Svaka poznata sedmorka proizvodi 21 razlicitih zadataka.
#
# Iz sedmorke uklanjam svaki moguci par brojeva.
#
# Mreza dobija pet poznatih brojeva i uci rekonstrukciju
# preostala dva sakrivena broja.
#
# Ne koriste se slucajne maske.
#
# FAZA 2 - REPRESENTATION LEARNING
#
# Encoder formira zajednicku reprezentaciju svih 21 pogleda
# na jednu istorijsku sedmorku.
#
# Redosled brojeva unutar kola nema uticaj.
#
# FAZA 3 - PREDICTIVE FINE-TUNING
#
# Nauceni encoder povezuje se sa vremenskim modelom.
#
# Model dobija trenutne i prethodne reprezentacije,
# kao i njihove promene kroz razlicite vremenske intervale.
#
# Gradijent verovatnoce naredne sedmorke prolazi
# kroz prediktivni model i prethodno nauceni encoder.
#
# FAZA 4 - EXACT NEXT
#
# Model formira mesavinu tri naucene raspodele
# nad skupovima od tacno sedam brojeva.
#
# Normalizacija koristi elementarne simetricne polinome.
#
# NEXT se dobija egzaktnim Branch and Bound algoritmom.
#
# ======================================================================

import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import random
import re
import math

from pathlib import Path
from itertools import combinations
from dataclasses import dataclass

import numpy as np

try:

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

except ImportError as error:

    raise ImportError(
        "Nedostaje PyTorch. "
        "Instalacija: python3 -m pip install torch"
    ) from error


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)

torch.manual_seed(39)

torch.set_num_threads(4)

torch.use_deterministic_algorithms(True)


# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

VISIBLE = 5
MASKED = 2

VIEWS = math.comb(
    K,
    MASKED
)

TOTAL_COMBINATIONS = math.comb(
    N,
    K
)

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

MAX_CONSECUTIVE = 4

COMPONENTS = 3

DEVICE = torch.device("cpu")
MODEL_DTYPE = torch.float32

PRETRAIN_BATCH = 256

DETAILS = False

EPS = 1.0e-14


# ======================================================================
# PARAMETRI MODELA
# ======================================================================

ENCODER_SIZES = (
    12,
    20,
)

PRETRAIN_EPOCHS = 18

FINETUNE_CHECKPOINTS = (
    4,
    10,
    20,
)

PREDICTION_SCALES = (
    0.10,
    0.25,
    0.50,
    1.00,
)

PRETRAIN_LR = 0.012
FINETUNE_LR = 0.006
ENCODER_LR = 0.002

WEIGHT_DECAY = 0.0005

GRADIENT_CLIP = 1.0

LOG_WEIGHT_LIMIT = 1.20

TEMPORAL_WINDOWS = (
    8,
    32,
    128,
)


# ======================================================================
# DETERMINISTICKE MASKE
#
# C(7,2) = 21
#
# Svaki moguci par pozicija sakriva se tacno jednom.
#
# Encoder dobija samo pet vidljivih brojeva.
# Identitet uklonjenih brojeva nije deo njegovog ulaza.
# ======================================================================

MASK_POSITIONS = np.asarray(
    list(
        combinations(
            range(K),
            MASKED
        )
    ),
    dtype=np.int64
)

VISIBLE_POSITIONS = np.asarray(
    [
        [
            position
            for position in range(K)
            if position not in pair
        ]
        for pair in MASK_POSITIONS
    ],
    dtype=np.int64
)


# ======================================================================
# STRUKTURE PODATAKA
# ======================================================================

@dataclass(frozen=True)
class Parameters:

    encoder_size: int
    epochs: int
    scale: float


@dataclass
class Dataset:

    draws: np.ndarray

    numbers: torch.Tensor
    visible: torch.Tensor
    hidden: torch.Tensor


@dataclass
class Distribution:

    weights: np.ndarray
    mixture: np.ndarray
    normalizers: np.ndarray
    coefficients: np.ndarray


@dataclass
class ModelResult:

    path: Path
    draws: np.ndarray

    parameters: Parameters

    validation: float
    test: float

    next_numbers: tuple
    next_probability: float

    distribution: Distribution
    representation: np.ndarray


# ======================================================================
# UCITAVANJE CSV FAJLOVA
# ======================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV fajl ne postoji: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            fields = re.split(
                r"[,;\s]+",
                line
            )

            if len(fields) != K:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Ocekivano je sedam brojeva."
                )

            try:

                numbers = tuple(
                    int(value)
                    for value in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Neispravna numericka vrednost."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Duplirani brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Broj van intervala 1-39."
                )

            rows.append(
                sorted(numbers)
            )

    draws = np.asarray(
        rows,
        dtype=np.int64
    )

    if len(draws) < 300:

        raise ValueError(
            f"{path.name} | Nedovoljno istorijskih kola."
        )

    return draws - 1


# ======================================================================
# SELF-SUPERVISED DATASET
#
# Za svako kolo pravimo:
#
# 21 skup od pet vidljivih brojeva.
# 21 odgovarajuci skup od dva sakrivena broja.
#
# Nema generisanja vestackih istorijskih kombinacija.
# ======================================================================

def prepare_dataset(draws):

    visible = draws[
        :,
        VISIBLE_POSITIONS
    ]

    hidden = draws[
        :,
        MASK_POSITIONS
    ]

    if visible.shape != (
        len(draws),
        VIEWS,
        VISIBLE
    ):

        raise RuntimeError(
            "Pogresna dimenzija vidljivih skupova."
        )

    if hidden.shape != (
        len(draws),
        VIEWS,
        MASKED
    ):

        raise RuntimeError(
            "Pogresna dimenzija sakrivenih skupova."
        )

    reconstructed = np.sort(
        np.concatenate(
            (
                visible,
                hidden
            ),
            axis=2
        ),
        axis=2
    )

    if not np.all(
        reconstructed
        == draws[:, None, :]
    ):

        raise RuntimeError(
            "Maskiranje nije sacuvalo originalne sedmorke."
        )

    return Dataset(
        draws=draws,
        numbers=torch.as_tensor(
            draws,
            dtype=torch.long
        ),
        visible=torch.as_tensor(
            visible,
            dtype=torch.long
        ),
        hidden=torch.as_tensor(
            hidden,
            dtype=torch.long
        )
    )


# ======================================================================
# DETERMINISTICKA INICIJALIZACIJA
#
# Pocetne vrednosti neuronskih parametara odredjujem 
# deterministickim trigonometrijskim funkcijama.
#
# Sve parametre dalje prilagodjava optimizator.
# ======================================================================

def deterministic_matrix(
    rows,
    columns,
    phase,
    gain
):

    i = torch.arange(
        1,
        rows + 1,
        dtype=torch.float64
    )[:, None]

    j = torch.arange(
        1,
        columns + 1,
        dtype=torch.float64
    )[None, :]

    values = (
        torch.sin(
            (i + phase)
            * (j + 0.37)
            * 1.618033988749895
        )
        +
        torch.cos(
            (i + 0.83)
            * (j + phase)
            * 0.754877666246693
        )
    )

    norm = torch.linalg.vector_norm(
        values,
        dim=1,
        keepdim=True
    )

    values = (
        gain
        * values
        / torch.clamp(
            norm,
            min=1.0e-12
        )
    )

    return values.to(
        dtype=MODEL_DTYPE
    )


class DeterministicLinear(nn.Module):

    def __init__(
        self,
        input_size,
        output_size,
        phase,
        gain=1.0
    ):

        super().__init__()

        self.weight = nn.Parameter(
            deterministic_matrix(
                output_size,
                input_size,
                phase,
                gain
            )
        )

        self.bias = nn.Parameter(
            torch.zeros(
                output_size,
                dtype=MODEL_DTYPE
            )
        )

    def forward(
        self,
        values
    ):

        return F.linear(
            values,
            self.weight,
            self.bias
        )


# ======================================================================
# DEEP SETS ENCODER
#
# Svaki broj dobija naucenu vektorsku reprezentaciju.
#
# Pet poznatih brojeva agregiram pomocu:
#
# 1. Srednje vrednosti njihovih reprezentacija.
# 2. Drugog momenta reprezentacija.
#
# Agregacija je invarijantna na permutaciju brojeva.
#
# Encoder ne vidi identitet dva sakrivena broja.
# ======================================================================

class SetEncoder(nn.Module):

    def __init__(
        self,
        size
    ):

        super().__init__()

        self.size = size

        self.embedding = nn.Parameter(
            deterministic_matrix(
                N,
                size,
                phase=0.43,
                gain=1.0
            )
        )

        self.element_transform = DeterministicLinear(
            size,
            size,
            phase=1.71,
            gain=1.10
        )

        self.set_transform = DeterministicLinear(
            2 * size,
            size,
            phase=2.83,
            gain=1.10
        )

        self.normalization = nn.LayerNorm(
            size
        )

    def forward(
        self,
        visible
    ):

        transformed = torch.tanh(
            self.element_transform(
                self.embedding
            )
        )

        elements = transformed[
            visible
        ]

        mean = elements.mean(
            dim=-2
        )

        second_moment = (
            elements ** 2
        ).mean(
            dim=-2
        )

        pooled = torch.cat(
            (
                mean,
                second_moment
            ),
            dim=-1
        )

        encoded = self.set_transform(
            pooled
        )

        encoded = self.normalization(
            encoded
        )

        return torch.tanh(
            encoded
        )


# ======================================================================
# SELF-SUPERVISED RECONSTRUCTION
#
# Ulaz:
#
# pet vidljivih brojeva.
#
# Cilj:
#
# vektor pripadnosti dva sakrivena broja.
#
# Koristimo regresiju vektora pripadnosti
# sa kvadratnom funkcijom greske.
#
# Greska se racuna samo za brojeve koje encoder nije video.
#
# Pet poznatih brojeva ne moze biti deo skrivenog para.
# ======================================================================

class MaskedReconstruction(nn.Module):

    def __init__(
        self,
        size
    ):

        super().__init__()

        self.encoder = SetEncoder(
            size
        )

        self.hidden_layer = DeterministicLinear(
            size,
            2 * size,
            phase=3.37,
            gain=0.90
        )

        self.reconstruction = DeterministicLinear(
            2 * size,
            N,
            phase=4.91,
            gain=0.35
        )

    def forward(
        self,
        visible
    ):

        representation = self.encoder(
            visible
        )

        internal = F.gelu(
            self.hidden_layer(
                representation
            )
        )

        reconstructed = self.reconstruction(
            internal
        )

        return reconstructed


def reconstruction_loss(
    prediction,
    visible,
    hidden
):

    target = torch.zeros_like(
        prediction
    )

    target.scatter_(
        -1,
        hidden,
        1.0
    )

    unknown = torch.ones_like(
        prediction
    )

    unknown.scatter_(
        -1,
        visible,
        0.0
    )

    error = (
        prediction - target
    ) ** 2

    masked_error = (
        error
        * unknown
    )

    reconstruction = (
        masked_error.sum(dim=-1)
        / (N - VISIBLE)
    )

    # --------------------------------------------------------------
    # Dodatna kontrola ukupne mase skrivene rekonstrukcije.
    #
    # Iz svake sedmorke sakrivena su tacno dva broja.
    # --------------------------------------------------------------

    predicted_mass = (
        prediction
        * unknown
    ).sum(
        dim=-1
    )

    mass_error = (
        (
            predicted_mass - MASKED
        ) / (N - VISIBLE)
    ) ** 2

    return (
        reconstruction
        + mass_error
    ).mean()


# ======================================================================
# FAZA 1 - SELF-SUPERVISED PRETRAINING
#
# Koristim samo kola dostupna unutar trening perioda.
#
# Maskiranje je potpuno deterministicko.
#
# Svako istorijsko kolo daje tacno 21 zadatak.
#
# Gradijenti svih blokova akumuliraju se pre jednog
# azuriranja parametara po epohi.
# ======================================================================

def pretrain_encoder(
    dataset,
    known_draws,
    encoder_size
):

    if not 1 <= known_draws <= len(dataset.draws):

        raise ValueError(
            "Neispravan broj kola za SSL predtrening."
        )

    model = MaskedReconstruction(
        encoder_size
    ).to(
        device=DEVICE,
        dtype=MODEL_DTYPE
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=PRETRAIN_LR,
        weight_decay=WEIGHT_DECAY,
        foreach=False
    )

    for epoch in range(
        1,
        PRETRAIN_EPOCHS + 1
    ):

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        total_loss = 0.0

        for start in range(
            0,
            known_draws,
            PRETRAIN_BATCH
        ):

            stop = min(
                start + PRETRAIN_BATCH,
                known_draws
            )

            visible = dataset.visible[
                start:stop
            ]

            hidden = dataset.hidden[
                start:stop
            ]

            prediction = model(
                visible
            )

            block_loss = reconstruction_loss(
                prediction,
                visible,
                hidden
            )

            loss = (
                block_loss
                * (stop - start)
                / known_draws
            )

            if not torch.isfinite(
                loss
            ).item():

                raise RuntimeError(
                    "Neispravna SSL rekonstrukciona greska."
                )

            loss.backward()

            total_loss += float(
                loss.detach().item()
            )

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP
        )

        if not torch.isfinite(
            gradient_norm
        ).item():

            raise RuntimeError(
                "Neispravan SSL gradijent."
            )

        optimizer.step()

        if DETAILS:

            print(
                f"PRETRAIN {epoch:02d} "
                f"| RECONSTRUCTION {total_loss:.10f}"
            )

    encoder = model.encoder

    encoder.eval()

    del optimizer
    del model

    return encoder


# ======================================================================
# FAZA 2 - MULTI-VIEW REPRESENTATION
#
# Svaka sedmorka ima 21 naucenu reprezentaciju.
#
# Izracunavamo:
#
# - srednju reprezentaciju
# - varijansu reprezentacija
#
# Varijansa pokazuje kako uklanjanje razlicitih parova
# menja naucenu strukturu jednog kola.
# ======================================================================

def multiview_representation(
    encoder,
    visible
):

    views = encoder(
        visible
    )

    mean = views.mean(
        dim=1
    )

    centered = (
        views - mean[:, None, :]
    )

    variance = (
        centered ** 2
    ).mean(
        dim=1
    )

    representation = torch.cat(
        (
            mean,
            variance
        ),
        dim=-1
    )

    return representation


# ======================================================================
# HRONOLOSKA AGREGACIJA NAUCENIH REPREZENTACIJA
#
# Za indeks t:
#
# - trenutna poznata reprezentacija
# - promena prema prethodnoj reprezentaciji
# - kumulativna reprezentacija cele istorije
# - lokalne vremenske reprezentacije
#
# Svaki prosek se zavrsava na trenutnom poznatom kolu.
#
# Buduce reprezentacije ne ulaze u prethodne ulaze.
# ======================================================================

def causal_context(
    representations
):

    length, width = representations.shape

    previous = torch.cat(
        (
            representations[:1],
            representations[:-1]
        ),
        dim=0
    )

    difference = (
        representations - previous
    )

    prefix = torch.cat(
        (
            torch.zeros(
                (1, width),
                dtype=representations.dtype,
                device=representations.device
            ),
            torch.cumsum(
                representations,
                dim=0
            )
        ),
        dim=0
    )

    ends = torch.arange(
        1,
        length + 1,
        dtype=torch.long,
        device=representations.device
    )

    global_mean = (
        prefix[ends]
        / ends[:, None].to(
            representations.dtype
        )
    )

    parts = [
        representations,
        difference,
        global_mean
    ]

    for window in TEMPORAL_WINDOWS:

        starts = torch.clamp(
            ends - window,
            min=0
        )

        denominator = (
            ends - starts
        )[:, None].to(
            representations.dtype
        )

        local_mean = (
            prefix[ends]
            - prefix[starts]
        ) / denominator

        parts.append(
            local_mean
        )

        parts.append(
            local_mean - global_mean
        )

    return torch.cat(
        parts,
        dim=-1
    )


# ======================================================================
# FAZA 3 - PREDICTIVE FINE-TUNING
#
# SSL encoder se prenosi u prediktivni model.
#
# Encoder ostaje aktivan tokom finog prilagodjavanja.
#
# Model proizvodi:
#
# 3 skupa od po 39 pozitivnih potencijala.
#
# 3 naucena koeficijenta mesavine.
#
# Svaka komponenta definise sopstvenu zajednicku
# raspodelu skupova od tacno sedam brojeva.
# ======================================================================

class PredictiveSSLModel(nn.Module):

    def __init__(
        self,
        encoder
    ):

        super().__init__()

        self.encoder = encoder

        size = encoder.size

        representation_size = (
            2 * size
        )

        context_parts = (
            3
            + 2 * len(TEMPORAL_WINDOWS)
        )

        context_size = (
            representation_size
            * context_parts
        )

        hidden_size = (
            2 * size
        )

        self.context_layer = DeterministicLinear(
            context_size,
            hidden_size,
            phase=5.73,
            gain=0.85
        )

        self.normalization = nn.LayerNorm(
            hidden_size
        )

        self.component_head = DeterministicLinear(
            hidden_size,
            COMPONENTS * N,
            phase=6.89,
            gain=0.25
        )

        self.mixture_head = DeterministicLinear(
            hidden_size,
            COMPONENTS,
            phase=8.17,
            gain=0.40
        )

    def encode_history(
        self,
        visible
    ):

        representation = multiview_representation(
            self.encoder,
            visible
        )

        context = causal_context(
            representation
        )

        hidden = self.context_layer(
            context
        )

        hidden = self.normalization(
            hidden
        )

        hidden = F.gelu(
            hidden
        )

        return hidden

    def predict_from_hidden(
        self,
        hidden
    ):

        raw_weights = self.component_head(
            hidden
        ).reshape(
            len(hidden),
            COMPONENTS,
            N
        )

        log_weights = (
            LOG_WEIGHT_LIMIT
            * torch.tanh(
                raw_weights
            )
        )

        mixture_logits = self.mixture_head(
            hidden
        )

        return log_weights, mixture_logits

    def forward(
        self,
        visible
    ):

        hidden = self.encode_history(
            visible
        )

        return self.predict_from_hidden(
            hidden
        )


# ======================================================================
# ELEMENTARNI SIMETRICNI POLINOMI
#
# Za komponentu c:
#
# w(c,i) = exp(log_weight(c,i))
#
# Z_c =
#
# suma_{S, |S|=7} proizvod_{i u S} w(c,i)
#
# Z_c je elementarni simetricni polinom sedmog stepena.
#
# Generisuci polinom:
#
# proizvod_i (1 + w(c,i)*z)
#
# Koeficijent uz z**7 daje trazenu normalizaciju.
#
# PyTorch operacije ostaju diferencijabilne.
# ======================================================================

def elementary_partition(
    weights,
    degree=K
):

    if weights.ndim != 3:

        raise ValueError(
            "Pogresna dimenzija tezina komponenata."
        )

    batch, components, n = weights.shape

    if degree > n:

        raise ValueError(
            "Stepen polinoma je veci od broja elemenata."
        )

    constant = torch.ones(
        (
            batch,
            components,
            1
        ),
        dtype=weights.dtype,
        device=weights.device
    )

    remaining = torch.zeros(
        (
            batch,
            components,
            degree
        ),
        dtype=weights.dtype,
        device=weights.device
    )

    coefficients = torch.cat(
        (
            constant,
            remaining
        ),
        dim=-1
    )

    for index in range(n):

        product = (
            coefficients[:, :, :-1]
            * weights[
                :,
                :,
                index:index + 1
            ]
        )

        coefficients = torch.cat(
            (
                constant,
                coefficients[:, :, 1:]
                + product
            ),
            dim=-1
        )

    return coefficients[
        :,
        :,
        degree
    ]


# ======================================================================
# ZAJEDNICKA RASPODELA SEDMORKE
#
# Komponenta c:
#
# P_c(S) =
#
# proizvod_{i u S} w(c,i) / Z_c
#
# Mesavina:
#
# pi = softmax(mixture_logits)
#
# P(S) = suma_c pi_c * P_c(S)
#
# Komponente se sabiraju na nivou kompletne kombinacije.
#
# Zato konacni maksimum ne mora biti maksimum nijedne
# pojedinacne komponente.
# ======================================================================

def structured_losses(
    log_weights,
    mixture_logits,
    targets,
    scale=1.0
):

    values = (
        log_weights.to(torch.float64)
        * scale
    )

    logits = mixture_logits.to(
        torch.float64
    )

    weights = torch.exp(
        values
    )

    partition = elementary_partition(
        weights,
        degree=K
    )

    target_indices = targets[
        :,
        None,
        :
    ].expand(
        -1,
        values.shape[1],
        -1
    )

    selected = values.gather(
        2,
        target_indices
    )

    component_log_probability = (
        selected.sum(dim=2)
        - torch.log(partition)
    )

    log_mixture = torch.log_softmax(
        logits,
        dim=1
    )

    joint_log_probability = torch.logsumexp(
        log_mixture
        + component_log_probability,
        dim=1
    )

    return -joint_log_probability


# ======================================================================
# OPTIMIZATOR ZA FINE-TUNING
#
# Encoder ima manju stopu ucenja da bi prethodno
# naucene reprezentacije ostale stabilne.
#
# Prediktivni deo koristi sopstvenu stopu ucenja.
# ======================================================================

def create_predictive_optimizer(model):

    encoder_parameters = list(
        model.encoder.parameters()
    )

    predictive_parameters = [

        parameter

        for name, parameter in model.named_parameters()

        if not name.startswith(
            "encoder."
        )
    ]

    return torch.optim.AdamW(
        [
            {
                "params": encoder_parameters,
                "lr": ENCODER_LR
            },
            {
                "params": predictive_parameters,
                "lr": FINETUNE_LR
            }
        ],
        weight_decay=WEIGHT_DECAY,
        foreach=False
    )


# ======================================================================
# FINE-TUNING JEDNE EPOHE
#
# known_draws = broj trenutno poznatih kola.
#
# Trening ulazi:
#
# 0,...,known_draws-2
#
# Trening ciljevi:
#
# 1,...,known_draws-1
#
# Svaki istorijski prelaz koristi se jednom po epohi.
#
# Hronologija ostaje nepromenjena.
# ======================================================================

def finetune_epoch(
    model,
    optimizer,
    dataset,
    known_draws
):

    model.train()

    optimizer.zero_grad(
        set_to_none=True
    )

    visible = dataset.visible[
        :known_draws - 1
    ]

    targets = dataset.numbers[
        1:known_draws
    ]

    log_weights, mixture_logits = model(
        visible
    )

    losses = structured_losses(
        log_weights,
        mixture_logits,
        targets,
        scale=1.0
    )

    loss = losses.mean()

    if not torch.isfinite(
        loss
    ).item():

        raise RuntimeError(
            "Neispravan SSL prediktivni NLL."
        )

    loss.backward()

    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=GRADIENT_CLIP
    )

    if not torch.isfinite(
        gradient_norm
    ).item():

        raise RuntimeError(
            "Neispravan fine-tuning gradijent."
        )

    optimizer.step()

    return float(
        loss.detach().item()
    )


# ======================================================================
# KREIRANJE PREDTRENIRANOG PREDIKTIVNOG MODELA
# ======================================================================

def create_pretrained_model(
    dataset,
    known_draws,
    encoder_size
):

    encoder = pretrain_encoder(
        dataset,
        known_draws,
        encoder_size
    )

    model = PredictiveSSLModel(
        encoder
    ).to(
        device=DEVICE,
        dtype=MODEL_DTYPE
    )

    return model


# ======================================================================
# KOMPLETNO UCENJE ZA IZABRANE PARAMETRE
# ======================================================================

def train_model(
    dataset,
    known_draws,
    parameters
):

    model = create_pretrained_model(
        dataset,
        known_draws,
        parameters.encoder_size
    )

    optimizer = create_predictive_optimizer(
        model
    )

    for epoch in range(
        1,
        parameters.epochs + 1
    ):

        loss = finetune_epoch(
            model,
            optimizer,
            dataset,
            known_draws
        )

        if DETAILS:

            print(
                f"FINE-TUNE {epoch:02d} "
                f"| TRAIN NLL {loss:.8f}"
            )

    model.eval()

    return model


# ======================================================================
# HRONOLOSKA EVALUACIJA
#
# Za ciljeve kola start,...,end-1
# koriste se reprezentacije kola start-1,...,end-2.
#
# Prethodno poznata kola mogu postati deo ulaza.
#
# Parametri mreze ostaju zamrznuti.
# ======================================================================

@torch.no_grad()
def evaluation_outputs(
    model,
    dataset,
    start,
    end
):

    if not 1 <= start < end <= len(dataset.draws):

        raise ValueError(
            "Neispravan evaluacioni period."
        )

    model.eval()

    hidden = model.encode_history(
        dataset.visible[
            :end - 1
        ]
    )

    block = hidden[
        start - 1:end - 1
    ]

    log_weights, mixture_logits = (
        model.predict_from_hidden(
            block
        )
    )

    targets = dataset.numbers[
        start:end
    ]

    if len(log_weights) != len(targets):

        raise RuntimeError(
            "Neispravno poravnanje SSL predikcija."
        )

    return (
        log_weights,
        mixture_logits,
        targets
    )


@torch.no_grad()
def evaluate_nll(
    log_weights,
    mixture_logits,
    targets,
    scale
):

    losses = structured_losses(
        log_weights,
        mixture_logits,
        targets,
        scale=scale
    )

    value = float(
        losses.mean().item()
    )

    if not math.isfinite(value) or value < 0.0:

        raise RuntimeError(
            "Neispravan evaluacioni NLL."
        )

    return value


# ======================================================================
# HRONOLOSKA VALIDACIJA
#
# Prvih 70 posto kola:
#
# - self-supervised predtrening
# - prediktivno fino prilagodjavanje
#
# Sledecih 15 posto:
#
# - izbor velicine encodera
# - izbor broja fine-tuning epoha
# - izbor intenziteta raspodele
#
# Poslednjih 15 posto ostaje za nezavisni test.
# ======================================================================

def select_parameters(
    dataset,
    train_end,
    validation_end
):

    best_parameters = None
    best_loss = np.inf

    for encoder_size in ENCODER_SIZES:

        model = create_pretrained_model(
            dataset,
            train_end,
            encoder_size
        )

        optimizer = create_predictive_optimizer(
            model
        )

        for epoch in range(
            1,
            max(FINETUNE_CHECKPOINTS) + 1
        ):

            training_loss = finetune_epoch(
                model,
                optimizer,
                dataset,
                train_end
            )

            if epoch not in FINETUNE_CHECKPOINTS:
                continue

            (
                log_weights,
                mixture_logits,
                targets
            ) = evaluation_outputs(
                model,
                dataset,
                train_end,
                validation_end
            )

            for scale in PREDICTION_SCALES:

                validation_loss = evaluate_nll(
                    log_weights,
                    mixture_logits,
                    targets,
                    scale
                )

                if DETAILS:

                    print(
                        f"ENCODER {encoder_size:02d} "
                        f"| EPOCH {epoch:02d} "
                        f"| SCALE {scale:.2f} "
                        f"| TRAIN {training_loss:.8f} "
                        f"| VALID {validation_loss:.8f}"
                    )

                if validation_loss < best_loss:

                    best_loss = validation_loss

                    best_parameters = Parameters(
                        encoder_size=encoder_size,
                        epochs=epoch,
                        scale=scale
                    )

            del log_weights
            del mixture_logits
            del targets

        del optimizer
        del model

    if best_parameters is None:

        raise RuntimeError(
            "Nije pronadjen validan SSL model."
        )

    return (
        best_parameters,
        float(best_loss)
    )


# ======================================================================
# NEZAVISNI HRONOLOSKI TEST
#
# Nakon izbora parametara ponavljam obe faze ucenja
# koristeci trening i validacioni period.
#
# Nijedno test kolo ne ulazi u predtrening
# ili fino prilagodjavanje.
# ======================================================================

def evaluate_test(
    dataset,
    validation_end,
    parameters
):

    model = train_model(
        dataset,
        validation_end,
        parameters
    )

    (
        log_weights,
        mixture_logits,
        targets
    ) = evaluation_outputs(
        model,
        dataset,
        validation_end,
        len(dataset.draws)
    )

    loss = evaluate_nll(
        log_weights,
        mixture_logits,
        targets,
        parameters.scale
    )

    del model

    return loss


# ======================================================================
# NEZAVISNA NUMPY NORMALIZACIJA
#
# Jednodimenzionalno dinamicko programiranje.
#
# Koristi se pri zavrsnoj konstrukciji raspodele
# i nezavisnim matematickim proverama.
# ======================================================================

def elementary_numpy(
    weights,
    degree=K
):

    coefficients = np.zeros(
        degree + 1,
        dtype=np.float64
    )

    coefficients[0] = 1.0

    for index, weight in enumerate(
        weights
    ):

        upper = min(
            degree,
            index + 1
        )

        for selected in range(
            upper,
            0,
            -1
        ):

            coefficients[selected] += (
                weight
                * coefficients[selected - 1]
            )

    return float(
        coefficients[degree]
    )


# ======================================================================
# KONSTRUKCIJA ZAVRSNE RASPODELE
# ======================================================================

def build_distribution(
    weights,
    mixture
):

    weights = np.asarray(
        weights,
        dtype=np.float64
    )

    mixture = np.asarray(
        mixture,
        dtype=np.float64
    )

    if weights.ndim != 2:

        raise ValueError(
            "Pogresna dimenzija zavrsnih tezina."
        )

    if len(weights) != len(mixture):

        raise ValueError(
            "Neusaglasen broj komponenata."
        )

    if not np.all(
        np.isfinite(weights)
    ):

        raise RuntimeError(
            "Neispravne SSL tezine."
        )

    if np.any(weights <= 0.0):

        raise RuntimeError(
            "Nepozitivna tezina komponente."
        )

    if not np.all(
        np.isfinite(mixture)
    ):

        raise RuntimeError(
            "Neispravni koeficijenti mesavine."
        )

    if np.any(mixture <= 0.0):

        raise RuntimeError(
            "Nepozitivan koeficijent mesavine."
        )

    mixture = (
        mixture / mixture.sum()
    )

    # Skaliranje redova ne menja raspodelu.
    #
    # Brojilac i imenilac svake komponente
    # imaju isti stepen K.

    weights = (
        weights
        / weights.max(
            axis=1,
            keepdims=True
        )
    )

    normalizers = np.asarray(
        [
            elementary_numpy(
                component,
                degree=K
            )
            for component in weights
        ],
        dtype=np.float64
    )

    if np.any(normalizers <= 0.0):

        raise RuntimeError(
            "Neispravna normalizacija komponenata."
        )

    if not np.all(
        np.isfinite(normalizers)
    ):

        raise RuntimeError(
            "Nekonacna normalizacija komponenata."
        )

    coefficients = (
        mixture / normalizers
    )

    total_mass = float(
        np.dot(
            coefficients,
            normalizers
        )
    )

    if not np.isclose(
        total_mass,
        1.0,
        atol=1.0e-12,
        rtol=0.0
    ):

        raise RuntimeError(
            "Mesavina raspodela nije normalizovana."
        )

    return Distribution(
        weights=weights,
        mixture=mixture,
        normalizers=normalizers,
        coefficients=coefficients
    )


# ======================================================================
# ZAVRSNO UCENJE NA CELOJ ISTORIJI
#
# Faza 1:
# svih n * 21 self-supervised zadataka.
#
# Faza 2:
# svih n-1 istorijskih prelaza.
#
# NEXT:
# poslednja poznata sedmorka i celokupna prethodna istorija.
# ======================================================================

def fit_final_distribution(
    dataset,
    parameters
):

    n = len(
        dataset.draws
    )

    model = train_model(
        dataset,
        n,
        parameters
    )

    with torch.no_grad():

        model.eval()

        hidden = model.encode_history(
            dataset.visible
        )

        final_hidden = hidden[
            -1:
        ]

        (
            log_weights,
            mixture_logits
        ) = model.predict_from_hidden(
            final_hidden
        )

        log_weights = (
            parameters.scale
            * log_weights.to(
                torch.float64
            )
        )

        weights_tensor = torch.exp(
            log_weights
        )

        mixture_tensor = torch.softmax(
            mixture_logits.to(
                torch.float64
            ),
            dim=1
        )

        torch_normalizers = elementary_partition(
            weights_tensor,
            degree=K
        )

        weights = (
            weights_tensor[0]
            .cpu()
            .numpy()
            .copy()
        )

        mixture = (
            mixture_tensor[0]
            .cpu()
            .numpy()
            .copy()
        )

        representation = (
            final_hidden[0]
            .cpu()
            .numpy()
            .copy()
        )

        reference = (
            torch_normalizers[0]
            .cpu()
            .numpy()
            .copy()
        )

    for index in range(
        len(weights)
    ):

        calculated = elementary_numpy(
            weights[index],
            degree=K
        )

        if not np.isclose(
            calculated,
            reference[index],
            atol=1.0e-9,
            rtol=1.0e-10
        ):

            raise RuntimeError(
                "PyTorch i NumPy normalizacije "
                "nisu saglasne."
            )

    distribution = build_distribution(
        weights,
        mixture
    )

    del model

    return (
        distribution,
        representation
    )


# ======================================================================
# VEROVATNOCA JEDNE SEDMORKE
# ======================================================================

def combination_probability(
    distribution,
    numbers
):

    indices = np.asarray(
        numbers,
        dtype=np.intp
    )

    n = distribution.weights.shape[1]

    if len(indices) != K:

        raise ValueError(
            "Potrebno je sedam brojeva."
        )

    if len(np.unique(indices)) != K:

        raise ValueError(
            "Sedmorka sadrzi duplikate."
        )

    if indices.min() < 0 or indices.max() >= n:

        raise ValueError(
            "Broj van prostora modela."
        )

    products = np.prod(
        distribution.weights[
            :,
            indices
        ],
        axis=1
    )

    probability = float(
        np.dot(
            distribution.coefficients,
            products
        )
    )

    if not np.isfinite(probability):

        raise RuntimeError(
            "Neispravna SSL verovatnoca."
        )

    if probability <= 0.0 or probability > 1.0 + 1.0e-10:

        raise RuntimeError(
            "Verovatnoca van intervala."
        )

    return probability


# ======================================================================
# PROVERA DOZVOLJENE NEXT KOMBINACIJE
# ======================================================================

def valid_next_numbers(
    numbers,
    n=N
):

    values = tuple(
        sorted(
            int(value)
            for value in numbers
        )
    )

    if len(values) != K:

        return False

    if len(set(values)) != K:

        return False

    if min(values) < 0 or max(values) >= n:

        return False

    for index in range(
        K - MAX_CONSECUTIVE
    ):

        if (
            values[index + MAX_CONSECUTIVE]
            - values[index]
            == MAX_CONSECUTIVE
        ):

            return False

    return True


# ======================================================================
# BIT MASKA UZASTOPNIH BROJEVA
#
# Svaki broj predstavlja jedan bit.
#
# Pet uzastopnih jedinica oznacava nedozvoljen niz.
# ======================================================================

def has_five_consecutive(mask):

    return bool(
        mask
        & (mask >> 1)
        & (mask >> 2)
        & (mask >> 3)
        & (mask >> 4)
    )


# ======================================================================
# BRANCH AND BOUND
#
# Za svaku komponentu i svaki preostali skup kandidata
# racunamo najveci moguci proizvod r preostalih tezina.
#
# B(c,i,r) =
#
# maksimum proizvoda r brojeva
# medju kandidatima i,...,n-1
#
# Rekurzija:
#
# B(c,i,r) = max(
#
#   B(c,i+1,r),
#
#   w(c,i) * B(c,i+1,r-1)
#
# )
#
# Svaka komponenta sme imati drugaciji optimalni nastavak.
#
# Zbir pojedinacnih maksimuma predstavlja validnu
# gornju granicu maksimuma zajednicke mesavine.
# ======================================================================

def suffix_product_bounds(
    ordered_weights
):

    components, n = ordered_weights.shape

    bounds = np.zeros(
        (
            n + 1,
            K + 1,
            components
        ),
        dtype=np.float64
    )

    bounds[:, 0, :] = 1.0

    for index in range(
        n - 1,
        -1,
        -1
    ):

        maximum_degree = min(
            K,
            n - index
        )

        for degree in range(
            1,
            maximum_degree + 1
        ):

            skip = bounds[
                index + 1,
                degree
            ]

            take = (
                ordered_weights[:, index]
                * bounds[
                    index + 1,
                    degree - 1
                ]
            )

            bounds[
                index,
                degree
            ] = np.maximum(
                skip,
                take
            )

    return bounds


# ======================================================================
# EXACT MIXTURE MAP
#
# Pretraga koristi sve brojeve od 1 do 39.
#
# Redosled pretrage bira se prema naucenim komponentama.
#
# Nijedan broj se unapred ne odbacuje.
#
# Grana pretrage se odbacuje samo ako:
#
# 1. Nema dovoljno preostalih brojeva.
# 2. Gornja granica ne moze pobediti trenutni maksimum.
# 3. Vec postoji pet uzastopnih brojeva.
#
# Ogranicenje nema uticaj na trening ili normalizaciju.
# ======================================================================

def exact_mixture_map(
    distribution,
    enforce_run=True
):

    weights = distribution.weights
    coefficients = distribution.coefficients

    components, n = weights.shape

    if n < K:

        raise ValueError(
            "Nedovoljno brojeva za sedmorku."
        )

    # --------------------------------------------------------------
    # Deterministicki redosled pretrage.
    #
    # Koristi se samo radi brzeg pronalazenja
    # dobrog pocetnog maksimuma.
    # --------------------------------------------------------------

    relative = (
        weights
        / weights.mean(
            axis=1,
            keepdims=True
        )
    )

    priority = np.sum(
        distribution.mixture[:, None]
        * relative,
        axis=0
    )

    order = np.argsort(
        -priority,
        kind="stable"
    )

    ordered_weights = weights[
        :,
        order
    ]

    bounds = suffix_product_bounds(
        ordered_weights
    )

    best_probability = -1.0
    best_numbers = None

    evaluated = 0
    pruned = 0
    forbidden = 0

    # --------------------------------------------------------------
    # Pocetne dozvoljene kombinacije iz pojedinacnih komponenata.
    #
    # Koriste se samo kao donja granica pretrage.
    # --------------------------------------------------------------

    for component in range(components):

        component_order = np.argsort(
            -weights[component],
            kind="stable"
        )

        candidate = tuple(
            sorted(
                int(value)
                for value in component_order[:K]
            )
        )

        if (
            enforce_run
            and not valid_next_numbers(
                candidate,
                n=n
            )
        ):
            continue

        probability = combination_probability(
            distribution,
            candidate
        )

        if probability > best_probability:

            best_probability = probability
            best_numbers = candidate

    # --------------------------------------------------------------
    # Rekurzivna egzaktna pretraga.
    # --------------------------------------------------------------

    def search(
        start,
        remaining,
        products,
        selected,
        bitmask
    ):

        nonlocal best_probability
        nonlocal best_numbers

        nonlocal evaluated
        nonlocal pruned
        nonlocal forbidden

        available = n - start

        if available < remaining:
            return

        if remaining == 0:

            probability = float(
                np.dot(
                    coefficients,
                    products
                )
            )

            evaluated += 1

            if probability > best_probability:

                best_probability = probability

                best_numbers = tuple(
                    sorted(selected)
                )

            return

        upper_bound = float(
            np.dot(
                coefficients * products,
                bounds[
                    start,
                    remaining
                ]
            )
        )

        # Mala numericka rezerva sprecava odbacivanje
        # grane zbog greske pokretnog zareza.

        if (
            best_probability > 0.0
            and upper_bound
            < best_probability * (1.0 - 1.0e-12)
        ):

            pruned += math.comb(
                available,
                remaining
            )

            return

        # ----------------------------------------------------------
        # Poslednji broj se procenjuje vektorizovano.
        # ----------------------------------------------------------

        if remaining == 1:

            candidate_values = (
                coefficients
                * products
            ) @ ordered_weights[:, start:]

            for offset, probability in enumerate(
                candidate_values
            ):

                number = int(
                    order[start + offset]
                )

                updated_mask = (
                    bitmask
                    | (1 << number)
                )

                if (
                    enforce_run
                    and has_five_consecutive(
                        updated_mask
                    )
                ):

                    forbidden += 1
                    continue

                evaluated += 1

                probability = float(
                    probability
                )

                if probability > best_probability:

                    best_probability = probability

                    best_numbers = tuple(
                        sorted(
                            selected + (number,)
                        )
                    )

            return

        # ----------------------------------------------------------
        # Svaki sledeci izbor koristi veci indeks pretrage.
        #
        # Tako se svaka kombinacija pojavljuje tacno jednom.
        # ----------------------------------------------------------

        limit = n - remaining + 1

        for position in range(
            start,
            limit
        ):

            number = int(
                order[position]
            )

            updated_mask = (
                bitmask
                | (1 << number)
            )

            if (
                enforce_run
                and has_five_consecutive(
                    updated_mask
                )
            ):

                forbidden += math.comb(
                    n - position - 1,
                    remaining - 1
                )

                continue

            next_products = (
                products
                * ordered_weights[:, position]
            )

            search(
                position + 1,
                remaining - 1,
                next_products,
                selected + (number,),
                updated_mask
            )

    search(
        start=0,
        remaining=K,
        products=np.ones(
            components,
            dtype=np.float64
        ),
        selected=(),
        bitmask=0
    )

    # --------------------------------------------------------------
    # Provera ukupnog prostora pretrage.
    # --------------------------------------------------------------

    expected = math.comb(
        n,
        K
    )

    accounted = (
        evaluated
        + pruned
        + forbidden
    )

    if accounted != expected:

        raise RuntimeError(
            f"Nepotpuna Branch and Bound pretraga: "
            f"{accounted} umesto {expected}."
        )

    if best_numbers is None:

        raise RuntimeError(
            "Nije pronadjena SSL NEXT kombinacija."
        )

    if enforce_run:

        if not valid_next_numbers(
            best_numbers,
            n=n
        ):

            raise RuntimeError(
                "SSL MAP rezultat krsi NEXT pravila."
            )

    reconstructed = combination_probability(
        distribution,
        best_numbers
    )

    if not np.isclose(
        reconstructed,
        best_probability,
        atol=1.0e-20,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Direktna i optimizovana verovatnoca "
            "nisu saglasne."
        )

    return (
        best_numbers,
        best_probability,
        evaluated,
        pruned,
        forbidden
    )


# ======================================================================
# NEZAVISNA PROVERA MASKIRANJA
#
# Svaka pozicija mora biti sakrivena sest puta
# i vidljiva petnaest puta.
# ======================================================================

def verify_masks():

    if len(MASK_POSITIONS) != 21:

        raise RuntimeError(
            "Pogresan broj SSL maski."
        )

    hidden_count = np.bincount(
        MASK_POSITIONS.ravel(),
        minlength=K
    )

    visible_count = np.bincount(
        VISIBLE_POSITIONS.ravel(),
        minlength=K
    )

    if not np.all(
        hidden_count == 6
    ):

        raise RuntimeError(
            "Nejednako maskiranje pozicija."
        )

    if not np.all(
        visible_count == 15
    ):

        raise RuntimeError(
            "Nejednaka vidljivost pozicija."
        )

    for index in range(VIEWS):

        intersection = np.intersect1d(
            MASK_POSITIONS[index],
            VISIBLE_POSITIONS[index]
        )

        if len(intersection) != 0:

            raise RuntimeError(
                "Sakriveni broj je dostupan encoderu."
            )


# ======================================================================
# PROVERA INVARIJANTNOSTI ENCODERA
#
# Promena redosleda pet vidljivih brojeva
# ne sme promeniti naucenu reprezentaciju.
# ======================================================================

@torch.no_grad()
def verify_encoder_invariance():

    encoder = SetEncoder(
        ENCODER_SIZES[0]
    )

    encoder.eval()

    visible = torch.tensor(
        [
            [
                [0, 4, 10, 17, 38],
                [2, 7, 11, 23, 31]
            ]
        ],
        dtype=torch.long
    )

    reordered = visible[
        :,
        :,
        [4, 2, 0, 3, 1]
    ]

    first = encoder(
        visible
    )

    second = encoder(
        reordered
    )

    if not torch.allclose(
        first,
        second,
        atol=2.0e-6,
        rtol=2.0e-6
    ):

        raise RuntimeError(
            "Redosled brojeva menja SSL reprezentaciju."
        )


# ======================================================================
# PROVERA HRONOLOGIJE
#
# Promena buducih reprezentacija ne sme menjati
# ranije formirane kontekste.
# ======================================================================

@torch.no_grad()
def verify_causality():

    values = torch.arange(
        40 * 16,
        dtype=torch.float64
    ).reshape(
        40,
        16
    )

    first = torch.sin(
        values * 0.017
    )

    second = first.clone()

    second[24:] = torch.cos(
        values[24:] * 0.039
    )

    context_first = causal_context(
        first
    )

    context_second = causal_context(
        second
    )

    if not torch.allclose(
        context_first[:24],
        context_second[:24],
        atol=1.0e-12,
        rtol=0.0
    ):

        raise RuntimeError(
            "Buduce reprezentacije menjaju prethodni kontekst."
        )


# ======================================================================
# PROVERA NORMALIZACIJE I GLOBALNOG MAKSIMUMA
#
# Mali deterministicki prostor od 12 brojeva.
#
# Direktna enumeracija svih sedmorki proverava:
#
# - normalizaciju svake komponente
# - normalizaciju mesavine
# - dozvoljeni maksimum
# - neograniceni maksimum
# - potpunost Branch and Bound pretrage
# ======================================================================

def verify_exact_model():

    n = 12

    component_index = np.arange(
        1,
        COMPONENTS + 1,
        dtype=np.float64
    )[:, None]

    number_index = np.arange(
        1,
        n + 1,
        dtype=np.float64
    )[None, :]

    weights = np.exp(
        0.40
        * np.sin(
            component_index
            * number_index
            * 0.71
        )
        +
        0.20
        * np.cos(
            component_index
            * (number_index + 1.0)
            * 0.43
        )
    )

    mixture = np.asarray(
        [0.20, 0.35, 0.45],
        dtype=np.float64
    )

    distribution = build_distribution(
        weights,
        mixture
    )

    direct_mass = 0.0

    direct_components = np.zeros(
        COMPONENTS,
        dtype=np.float64
    )

    direct_maximum = -1.0
    unrestricted_maximum = -1.0

    for subset in combinations(
        range(n),
        K
    ):

        indices = np.asarray(
            subset,
            dtype=np.intp
        )

        component_products = np.prod(
            distribution.weights[
                :,
                indices
            ],
            axis=1
        )

        direct_components += (
            component_products
            / distribution.normalizers
        )

        probability = combination_probability(
            distribution,
            subset
        )

        direct_mass += probability

        unrestricted_maximum = max(
            unrestricted_maximum,
            probability
        )

        if valid_next_numbers(
            subset,
            n=n
        ):

            direct_maximum = max(
                direct_maximum,
                probability
            )

    if not np.allclose(
        direct_components,
        1.0,
        atol=1.0e-11,
        rtol=0.0
    ):

        raise RuntimeError(
            "Komponente SSL raspodele nisu normalizovane."
        )

    if not np.isclose(
        direct_mass,
        1.0,
        atol=1.0e-11,
        rtol=0.0
    ):

        raise RuntimeError(
            "SSL mesavina nije normalizovana."
        )

    (
        _,
        optimized_probability,
        _,
        _,
        _
    ) = exact_mixture_map(
        distribution,
        enforce_run=True
    )

    if not np.isclose(
        optimized_probability,
        direct_maximum,
        atol=1.0e-13,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Branch and Bound nije pronasao dozvoljeni maksimum."
        )

    (
        _,
        optimized_unrestricted,
        _,
        _,
        _
    ) = exact_mixture_map(
        distribution,
        enforce_run=False
    )

    if not np.isclose(
        optimized_unrestricted,
        unrestricted_maximum,
        atol=1.0e-13,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Branch and Bound nije pronasao globalni maksimum."
        )


# ======================================================================
# PROVERA GRADIJENTA PREDIKTIVNE RASPODELE
#
# PyTorch gradijente proveravam centralnom
# konacnom razlikom.
# ======================================================================

def verify_gradient():

    n = 10

    values = torch.arange(
        COMPONENTS * n,
        dtype=torch.float64
    ).reshape(
        1,
        COMPONENTS,
        n
    )

    log_weights = (
        0.25
        * torch.sin(
            values * 0.73
        )
    )

    logits = torch.tensor(
        [
            [0.20, -0.30, 0.10]
        ],
        dtype=torch.float64
    )

    targets = torch.tensor(
        [
            [0, 1, 3, 4, 6, 8, 9]
        ],
        dtype=torch.long
    )

    log_weights.requires_grad_(True)
    logits.requires_grad_(True)

    loss = structured_losses(
        log_weights,
        logits,
        targets,
        scale=0.75
    ).mean()

    gradient_weights, gradient_logits = torch.autograd.grad(
        loss,
        (
            log_weights,
            logits
        )
    )

    step = 1.0e-5

    with torch.no_grad():

        for component in range(COMPONENTS):

            for number in range(n):

                positive = log_weights.detach().clone()
                negative = log_weights.detach().clone()

                positive[
                    0,
                    component,
                    number
                ] += step

                negative[
                    0,
                    component,
                    number
                ] -= step

                positive_loss = structured_losses(
                    positive,
                    logits,
                    targets,
                    scale=0.75
                ).item()

                negative_loss = structured_losses(
                    negative,
                    logits,
                    targets,
                    scale=0.75
                ).item()

                numerical = (
                    positive_loss
                    - negative_loss
                ) / (2.0 * step)

                analytical = float(
                    gradient_weights[
                        0,
                        component,
                        number
                    ].item()
                )

                if not np.isclose(
                    numerical,
                    analytical,
                    atol=1.0e-7,
                    rtol=1.0e-6
                ):

                    raise RuntimeError(
                        "Neispravan gradijent SSL komponente."
                    )

        for component in range(COMPONENTS):

            positive = logits.detach().clone()
            negative = logits.detach().clone()

            positive[0, component] += step
            negative[0, component] -= step

            positive_loss = structured_losses(
                log_weights,
                positive,
                targets,
                scale=0.75
            ).item()

            negative_loss = structured_losses(
                log_weights,
                negative,
                targets,
                scale=0.75
            ).item()

            numerical = (
                positive_loss
                - negative_loss
            ) / (2.0 * step)

            analytical = float(
                gradient_logits[
                    0,
                    component
                ].item()
            )

            if not np.isclose(
                numerical,
                analytical,
                atol=1.0e-7,
                rtol=1.0e-6
            ):

                raise RuntimeError(
                    "Neispravan gradijent koeficijenta mesavine."
                )


# ======================================================================
# PROVERA PRENOSA GRADIJENTA DO SSL ENCODERA
#
# Prediktivna greska mora menjati prethodno naucene
# reprezentacije brojeva.
# ======================================================================

def verify_encoder_gradient():

    encoder = SetEncoder(
        ENCODER_SIZES[0]
    )

    model = PredictiveSSLModel(
        encoder
    )

    draws = np.asarray(
        [
            [0, 3, 5, 11, 19, 23, 35],
            [2, 6, 9, 12, 21, 27, 38],
            [1, 4, 8, 16, 22, 29, 36],
            [3, 7, 10, 17, 25, 31, 37],
            [2, 5, 13, 20, 24, 30, 34]
        ],
        dtype=np.int64
    )

    visible = torch.as_tensor(
        draws[
            :-1,
            VISIBLE_POSITIONS
        ],
        dtype=torch.long
    )

    targets = torch.as_tensor(
        draws[1:],
        dtype=torch.long
    )

    log_weights, logits = model(
        visible
    )

    loss = structured_losses(
        log_weights,
        logits,
        targets
    ).mean()

    gradient = torch.autograd.grad(
        loss,
        model.encoder.embedding
    )[0]

    if not torch.isfinite(
        gradient
    ).all().item():

        raise RuntimeError(
            "Neispravan gradijent SSL encodera."
        )

    norm = float(
        torch.linalg.vector_norm(
            gradient
        ).item()
    )

    if norm <= EPS:

        raise RuntimeError(
            "Prediktivna greska ne utice na SSL encoder."
        )


# ======================================================================
# FORMATIRANJE
# ======================================================================

def format_numbers(numbers):

    return " ".join(
        f"{int(number):02d}"
        for number in numbers
    )


# ======================================================================
# JEDAN NEZAVISAN MODEL ZA JEDAN CSV
# ======================================================================

def run_model(path):

    draws = load_csv(
        path
    )

    dataset = prepare_dataset(
        draws
    )

    n = len(draws)

    train_end = int(
        n * TRAIN_RATIO
    )

    validation_end = int(
        n
        * (
            TRAIN_RATIO
            + VALIDATION_RATIO
        )
    )

    if not (
        2 <= train_end
        < validation_end
        < n
    ):

        raise RuntimeError(
            "Neispravna hronoloska podela."
        )

    # --------------------------------------------------------------
    # VALIDACIJA
    # --------------------------------------------------------------

    parameters, validation_loss = select_parameters(
        dataset,
        train_end,
        validation_end
    )

    # --------------------------------------------------------------
    # NEZAVISNI TEST
    # --------------------------------------------------------------

    test_loss = evaluate_test(
        dataset,
        validation_end,
        parameters
    )

    # --------------------------------------------------------------
    # ZAVRSNO UCENJE OBE FAZE NA CELOJ ISTORIJI
    # --------------------------------------------------------------

    distribution, representation = fit_final_distribution(
        dataset,
        parameters
    )

    # --------------------------------------------------------------
    # PROVERA DEGENERACIJE
    # --------------------------------------------------------------

    component_spreads = np.ptp(
        distribution.weights,
        axis=1
    )

    if np.max(component_spreads) <= EPS:

        raise RuntimeError(
            "SSL model je proizveo degenerisanu raspodelu."
        )

    # --------------------------------------------------------------
    # EXACT NEXT MAP
    # --------------------------------------------------------------

    (
        best_combination,
        best_probability,
        evaluated,
        pruned,
        forbidden
    ) = exact_mixture_map(
        distribution,
        enforce_run=True
    )

    next_numbers = tuple(
        int(number) + 1
        for number in best_combination
    )

    # --------------------------------------------------------------
    # KRATAK ISPIS
    # --------------------------------------------------------------

    print(path.name)

    print(
        f"VALIDACIJA | NLL {validation_loss:.8f}"
    )

    print(
        f"TEST       | NLL {test_loss:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(next_numbers)}"
    )

    # --------------------------------------------------------------
    # OPCIONA DIJAGNOSTIKA
    # --------------------------------------------------------------

    if DETAILS:

        print(
            f"KOLA       | {n}"
        )

        print(
            f"SSL ZADACI | {n * VIEWS}"
        )

        print(
            f"PRELAZI    | {n - 1}"
        )

        print(
            f"TRENING    | {train_end}"
        )

        print(
            f"VALIDACIJA | {validation_end - train_end}"
        )

        print(
            f"TEST       | {n - validation_end}"
        )

        print(
            f"ENCODER    | {parameters.encoder_size}"
        )

        print(
            f"PRETRAIN   | {PRETRAIN_EPOCHS}"
        )

        print(
            f"FINE-TUNE  | {parameters.epochs}"
        )

        print(
            f"SCALE      | {parameters.scale:.6f}"
        )

        print(
            f"KOMPONENTE | {COMPONENTS}"
        )

        print(
            "MIXTURE    |",
            " ".join(
                f"{value:.8f}"
                for value in distribution.mixture
            )
        )

        print(
            f"P(NEXT)    | {best_probability:.14e}"
        )

        print(
            f"EVALUATED  | {evaluated}"
        )

        print(
            f"PRUNED     | {pruned}"
        )

        print(
            f"FORBIDDEN  | {forbidden}"
        )

        print(
            f"UKUPNO     | {evaluated + pruned + forbidden}"
        )

        (
            unrestricted,
            unrestricted_probability,
            _,
            _,
            _
        ) = exact_mixture_map(
            distribution,
            enforce_run=False
        )

        if best_probability > (
            unrestricted_probability
            * (1.0 + 1.0e-10)
        ):

            raise RuntimeError(
                "Ograniceni maksimum je veci "
                "od globalnog maksimuma."
            )

        if unrestricted != best_combination:

            raw_numbers = tuple(
                int(number) + 1
                for number in unrestricted
            )

            print(
                f"RAW MAP    | {format_numbers(raw_numbers)}"
            )

            print(
                f"RAW P      | {unrestricted_probability:.14e}"
            )

    print()

    result = ModelResult(
        path=path,
        draws=draws,
        parameters=parameters,
        validation=validation_loss,
        test=test_loss,
        next_numbers=next_numbers,
        next_probability=best_probability,
        distribution=distribution,
        representation=representation
    )

    del dataset

    return result


# ======================================================================
# EGZAKTNI SKALARNI PROIZVOD DVE RASPODELE
#
# Za dve mesavine P i Q:
#
# suma_S P(S)*Q(S)
#
# =
#
# suma_c,d alpha_c * beta_d
# * e7(w_c * v_d)
#
# Ovim mogu porediti cele raspodele
# bez enumeracije svih 15.380.937 sedmorki.
# ======================================================================

def distribution_inner_product(
    first,
    second
):

    total = 0.0

    for i in range(
        len(first.mixture)
    ):

        for j in range(
            len(second.mixture)
        ):

            product_weights = (
                first.weights[i]
                * second.weights[j]
            )

            overlap = elementary_numpy(
                product_weights,
                degree=K
            )

            total += (
                first.coefficients[i]
                * second.coefficients[j]
                * overlap
            )

    return float(total)


def distribution_distance(
    first,
    second
):

    aa = distribution_inner_product(
        first,
        first
    )

    bb = distribution_inner_product(
        second,
        second
    )

    ab = distribution_inner_product(
        first,
        second
    )

    squared = (
        aa
        + bb
        - 2.0 * ab
    )

    reference = max(
        aa + bb,
        np.finfo(np.float64).tiny
    )

    if squared < -1.0e-10 * reference:

        raise RuntimeError(
            "Neispravna udaljenost SSL raspodela."
        )

    squared = max(
        squared,
        0.0
    )

    return math.sqrt(
        squared / reference
    )


# ======================================================================
# PROVERA ISTIH NEXT REZULTATA
#
# Proveravam kompletnu naucenu raspodelu sedmorki.
#
# Razliciti redosledi komponenata mesavine ne menjaju
# rezultat ove provere.
#
# Jednake NEXT kombinacije ne menjamo proizvoljno.
# ======================================================================

def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.draws,
            second.draws
        )

        distance = distribution_distance(
            first.distribution,
            second.distribution
        )

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(first.path.name)
        print(second.path.name)

        if same_history:

            print(
                "Ulazne istorije su identicne."
            )

        elif distance <= 1.0e-7:

            print(
                "UPOZORENJE | Razlicite istorije daju "
                "prakticno iste SSL raspodele."
            )

        else:

            print(
                "Razlicite SSL raspodele imaju "
                "isti dozvoljeni MAP maksimum."
            )

        if DETAILS:

            print(
                f"L2 RELATIVE | {distance:.12e}"
            )

            print(
                f"P1          | {first.next_probability:.14e}"
            )

            print(
                f"P2          | {second.next_probability:.14e}"
            )

            if (
                first.representation.shape
                == second.representation.shape
            ):

                representation_difference = float(
                    np.linalg.norm(
                        first.representation
                        - second.representation
                    )
                )

                print(
                    f"REP DIFF    | {representation_difference:.12e}"
                )

        print()


# ======================================================================
# MAIN
# ======================================================================

def main():

    # ==================================================================
    # CSV FAJLOVI
    # ==================================================================

    FILES = (
        Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
        Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
        Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
    )

    print("=" * 66)
    print("ML Self-Supervised Learning V1")
    print("Masked Set Reconstruction | Predictive Fine-Tuning")
    print("Mixture Distribution | Exact Branch and Bound MAP")
    print("=" * 66)
    print()

    # --------------------------------------------------------------
    # PROVERA CSV FAJLOVA
    # --------------------------------------------------------------

    for path in FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"CSV fajl ne postoji: {path}"
            )

    # --------------------------------------------------------------
    # INTERNE DETERMINISTICKE PROVERE
    # --------------------------------------------------------------

    verify_masks()

    verify_encoder_invariance()

    verify_causality()

    verify_exact_model()

    verify_gradient()

    verify_encoder_gradient()

    if DETAILS:

        print(
            f"PYTORCH    | {torch.__version__}"
        )

        print(
            f"DEVICE     | {DEVICE}"
        )

        print(
            f"THREADS    | {torch.get_num_threads()}"
        )

        print(
            f"SSL VIEWS  | {VIEWS}"
        )

        print(
            f"KOMBINACIJE| {TOTAL_COMBINATIONS}"
        )

        print()

    # --------------------------------------------------------------
    # TRI NEZAVISNA MODELA
    # --------------------------------------------------------------

    results = []

    for path in FILES:

        result = run_model(
            path
        )

        results.append(
            result
        )

    check_duplicate_results(
        results
    )

    print("=" * 66)


# ======================================================================
# POKRETANJE
# ======================================================================

if __name__ == "__main__":

    main()



"""
==================================================================
ML Self-Supervised Learning V1
Masked Set Reconstruction | Predictive Fine-Tuning
Mixture Distribution | Exact Branch and Bound MAP
==================================================================

loto7_4736_k99.csv
VALIDACIJA | NLL 16.54501756
TEST       | NLL 16.54727965
NEXT       | 08 09 23 26 29 34 38

loto7_4736_k99_loto_2990.csv
VALIDACIJA | NLL 16.54811265
TEST       | NLL 16.54859799
NEXT       | 03 08 22 23 25 26 34

loto7_4736_k99_loto_plus_1746.csv
VALIDACIJA | NLL 16.54098641
TEST       | NLL 16.55419039
NEXT       | 02 05 13 18 25 30 31

==================================================================
"""



"""
Self-Supervised Learning (SSL) 

Masked Predictive Learning 

- Omogućava više zadataka učenja iz svakog istorijskog kola.
- Uči skrivene zavisnosti između brojeva i njihovih kombinacija.
- Koristi determinističko maskiranje poznatih podataka.
- Omogućava predtreniranje na istorijskim strukturama i naknadno prilagođavanje za NEXT.
- Pogodan je za relativno male skupove podataka i M1 sa 16 GB RAM-a.

Za NEXT koristim dve faze učenja:
1. Self-Supervised Pretraining — rekonstrukcija sistematski sakrivenih delova istorijskih kola.
2. Predictive Fine-Tuning — učenje zajedničke raspodele naredne sedmorke iz prethodno naučenih reprezentacija.


Representation Learning & Modern AI
- Self-Supervised Pretraining: iz svake sedmorke dobijam 21 različit zadatak rekonstrukcije dva sakrivena broja.
- Representation Learning: neuronska mreža uči zajedničku reprezentaciju kombinacije.
- Predictive Fine-Tuning: naučene reprezentacije prilagođavaju se predikciji narednog kola.
- Mixture Distribution: tri neuronske komponente zajednički određuju raspodelu sedmorke.
- Exact MAP: Branch and Bound sa matematičkom gornjom granicom.


Posebnost ovog modela je što iz 4.736 istorijskih kola dobija 99.456 zadataka za predtreniranje, a zatim koristi svih 4.735 istorijskih prelaza za završno prediktivno učenje. 
Ti zadaci dele iste izvorne podatke i nisu nezavisna nova kola.

Ugrađene su provere maskiranja, hronologije, prenosa gradijenata do encodera, normalizacije raspodele i globalnog maksimuma.
"""
