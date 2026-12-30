# Standard normal functions for compiled code, equivalent to scipy.stats.norm.
# The quantile follows the Cephes ndtri algorithm used by scipy.special.ndtri.

import math
from numba import njit


@njit(cache=True)
def _norm_pdf(z):
    return math.exp(-0.5 * z * z) * 0.3989422804014327


@njit(cache=True)
def _norm_sf(z):
    return 0.5 * math.erfc(z * 0.7071067811865476)


@njit(cache=True)
def _norm_cdf(z):
    return 0.5 * math.erfc(-z * 0.7071067811865476)


@njit(cache=True)
def _norm_ppf(p, log_input=False):
    if log_input:
        log_p = p
        if log_p >= 0.0:
            return 1e300
        if log_p <= -2.0:
            x = math.sqrt(-2.0 * log_p)
            x0 = x - math.log(x) / x
            z = 1.0 / x
            if x < 8.0:
                num = 4.05544892305962419923e+00
                num = num * z + 3.15251094599893866154e+01
                num = num * z + 5.71628192246421288162e+01
                num = num * z + 4.40805073893200834700e+01
                num = num * z + 1.46849561928858024014e+01
                num = num * z + 2.18663306850790267539e+00
                num = num * z + (-1.40256079171354495875e-01)
                num = num * z + (-3.50424626827848203418e-02)
                num = num * z + (-8.57456785154685413611e-04)
                den = z + 1.57799883256466749731e+01
                den = den * z + 4.53907635128879210584e+01
                den = den * z + 4.13172038254672030440e+01
                den = den * z + 1.50425385692907503408e+01
                den = den * z + 2.50464946208309415979e+00
                den = den * z + (-1.42182922854787788574e-01)
                den = den * z + (-3.80806407691578277194e-02)
                den = den * z + (-9.33259480895457427372e-04)
            else:
                num = 3.23774891776946035970e+00
                num = num * z + 6.91522889068984211695e+00
                num = num * z + 3.93881025292474443415e+00
                num = num * z + 1.33303460815807542389e+00
                num = num * z + 2.01485389549179081538e-01
                num = num * z + 1.23716634817820021358e-02
                num = num * z + 3.01581553508235416007e-04
                num = num * z + 2.65806974686737550832e-06
                num = num * z + 6.23974539184983293730e-09
                den = z + 6.02427039364742014255e+00
                den = den * z + 3.67983563856160859403e+00
                den = den * z + 1.37702099489081330271e+00
                den = den * z + 2.16236993594496635890e-01
                den = den * z + 1.34204006088543189037e-02
                den = den * z + 3.28014464682127739104e-04
                den = den * z + 2.89247864745380683936e-06
                den = den * z + 6.79019408009981274425e-09
            x1 = z * num / den
            return -(x0 - x1)
        p = math.exp(log_p)

    if p <= 0.0:
        return -1e300
    if p >= 1.0:
        return 1e300

    EXP_NEG2 = 0.13533528323661269189

    code = 1
    y = p
    if y > 1.0 - EXP_NEG2:
        y = 1.0 - y
        code = 0

    if y > EXP_NEG2:
        y = y - 0.5
        y2 = y * y

        num = -5.99633501014107895267e+01
        num = num * y2 + 9.80010754185999661536e+01
        num = num * y2 + (-5.66762857469070293439e+01)
        num = num * y2 + 1.39312609387279679503e+01
        num = num * y2 + (-1.23916583867381258016e+00)

        den = y2 + 1.95448858338141759834e+00
        den = den * y2 + 4.67627912898881538453e+00
        den = den * y2 + 8.63602421390890590575e+01
        den = den * y2 + (-2.25462687854119370527e+02)
        den = den * y2 + 2.00260212380060660359e+02
        den = den * y2 + (-8.20372256168333339912e+01)
        den = den * y2 + 1.59056225126211695515e+01
        den = den * y2 + (-1.18331621121330003142e+00)

        x = y + y * (y2 * num / den)
        x = x * 2.50662827463100050242e+00
        return x

    x = math.sqrt(-2.0 * math.log(y))
    x0 = x - math.log(x) / x

    z = 1.0 / x
    if x < 8.0:
        num = 4.05544892305962419923e+00
        num = num * z + 3.15251094599893866154e+01
        num = num * z + 5.71628192246421288162e+01
        num = num * z + 4.40805073893200834700e+01
        num = num * z + 1.46849561928858024014e+01
        num = num * z + 2.18663306850790267539e+00
        num = num * z + (-1.40256079171354495875e-01)
        num = num * z + (-3.50424626827848203418e-02)
        num = num * z + (-8.57456785154685413611e-04)

        den = z + 1.57799883256466749731e+01
        den = den * z + 4.53907635128879210584e+01
        den = den * z + 4.13172038254672030440e+01
        den = den * z + 1.50425385692907503408e+01
        den = den * z + 2.50464946208309415979e+00
        den = den * z + (-1.42182922854787788574e-01)
        den = den * z + (-3.80806407691578277194e-02)
        den = den * z + (-9.33259480895457427372e-04)
    else:
        num = 3.23774891776946035970e+00
        num = num * z + 6.91522889068984211695e+00
        num = num * z + 3.93881025292474443415e+00
        num = num * z + 1.33303460815807542389e+00
        num = num * z + 2.01485389549179081538e-01
        num = num * z + 1.23716634817820021358e-02
        num = num * z + 3.01581553508235416007e-04
        num = num * z + 2.65806974686737550832e-06
        num = num * z + 6.23974539184983293730e-09

        den = z + 6.02427039364742014255e+00
        den = den * z + 3.67983563856160859403e+00
        den = den * z + 1.37702099489081330271e+00
        den = den * z + 2.16236993594496635890e-01
        den = den * z + 1.34204006088543189037e-02
        den = den * z + 3.28014464682127739104e-04
        den = den * z + 2.89247864745380683936e-06
        den = den * z + 6.79019408009981274425e-09

    x1 = z * num / den
    x = x0 - x1
    if code != 0:
        x = -x
    return x
