<?php
declare(strict_types=1);

namespace VehicleApi;

/**
 * Feature engineering: PHP port of ml/features.py engineer() (used at training time).
 *
 * Follows the ALY6040 Group 1 report (Sections 6-7): temporal, odometer, manufacturer,
 * condition, fuel, transmission, body-type and title features. Returns the 50 engineered
 * features in the same order as the training frame; NAN marks a missing value
 * (filled later by the model's median imputer).
 */
final class Features
{
    public const REFERENCE_YEAR = 2021; // report Sec 6.1: current year (2021) minus manufacturing year

    public const CLASSES = ['Budget', 'Mid-Range', 'Premium', 'Luxury'];

    public const RAW_INPUTS = ['year', 'odometer', 'manufacturer', 'condition', 'cylinders', 'fuel',
        'title_status', 'transmission', 'drive', 'type'];

    public const LUXURY = ['bmw', 'mercedes-benz', 'audi', 'lexus', 'porsche', 'jaguar', 'land rover',
        'cadillac', 'infiniti', 'acura', 'lincoln', 'tesla', 'volvo', 'genesis', 'alfa-romeo', 'maserati',
        'ferrari', 'aston-martin', 'bentley', 'rolls-royce', 'lamborghini', 'mclaren'];
    public const RELIABLE = ['toyota', 'honda', 'nissan', 'lexus', 'mazda', 'subaru', 'acura', 'hyundai', 'kia'];
    public const AMERICAN = ['ford', 'chevrolet', 'gmc', 'ram', 'dodge', 'jeep', 'chrysler', 'buick',
        'cadillac', 'lincoln', 'tesla', 'pontiac', 'saturn', 'mercury', 'harley-davidson'];
    public const EUROPEAN = ['bmw', 'mercedes-benz', 'audi', 'volkswagen', 'volvo', 'porsche', 'jaguar',
        'land rover', 'mini', 'fiat', 'alfa-romeo', 'ferrari', 'aston-martin', 'bentley', 'rolls-royce',
        'lamborghini', 'maserati', 'mclaren', 'smart'];
    public const JAPANESE = ['toyota', 'honda', 'nissan', 'mazda', 'subaru', 'mitsubishi', 'lexus',
        'acura', 'infiniti', 'suzuki', 'isuzu', 'datsun'];
    public const CONDITION_MAP = ['salvage' => 0, 'fair' => 1, 'good' => 2, 'excellent' => 3, 'like new' => 4, 'new' => 5];

    /** Feature names, in model input order. */
    public const NAMES = ['year', 'vehicle_age', 'age_squared', 'is_new', 'is_old', 'is_vintage',
        'age_category_numeric', 'decade', 'is_2010s', 'is_2000s', 'odometer', 'log_odometer',
        'sqrt_odometer', 'mileage_category_numeric', 'low_mileage', 'high_mileage', 'very_high_mileage',
        'mileage_per_year', 'low_mileage_for_age', 'high_mileage_for_age', 'mileage_age_interaction',
        'is_luxury', 'is_reliable', 'is_american', 'is_european', 'is_japanese', 'brand_tier_numeric',
        'condition_numeric', 'condition_missing', 'is_excellent_or_better', 'cylinders',
        'cylinders_missing', 'fuel_gas', 'fuel_diesel', 'fuel_hybrid', 'fuel_electric', 'is_automatic',
        'is_manual', 'type_suv', 'type_sedan', 'type_truck', 'type_coupe_convertible', 'type_van',
        'type_hatch_wagon', 'clean_title', 'salvage_or_rebuilt', 'lien_title', 'drive_4wd', 'drive_fwd',
        'drive_rwd'];

    /**
     * Raw listing fields -> 50 engineered features (floats, NAN = missing).
     *
     * @param array<string, mixed> $row year (int) and odometer (float) are already validated.
     * @return list<float>
     */
    public static function engineer(array $row): array
    {
        $txt = [];
        foreach (['manufacturer', 'condition', 'fuel', 'title_status', 'transmission', 'drive', 'type'] as $c) {
            $txt[$c] = self::lower($row[$c] ?? null);
        }
        $year = (float) $row['year'];
        $odo = max((float) $row['odometer'], 0.0);
        $cyl = self::cylinders($row['cylinders'] ?? null);

        $f = [];
        // --- 6.1 temporal (10)
        $age = max(self::REFERENCE_YEAR - $year, 0.0);
        $f['year'] = $year;
        $f['vehicle_age'] = $age;
        $f['age_squared'] = $age ** 2;
        $f['is_new'] = self::b($age <= 3);
        $f['is_old'] = self::b($age >= 15);
        $f['is_vintage'] = self::b($age >= 25);
        $f['age_category_numeric'] = self::cut($age, [3, 7, 12, 20], [1, 2, 3, 4, 5]);
        $f['decade'] = floor($year / 10) * 10;
        $f['is_2010s'] = self::b($year >= 2010 && $year <= 2019);
        $f['is_2000s'] = self::b($year >= 2000 && $year <= 2009);
        // --- 6.2 odometer (11 incl. raw)
        $f['odometer'] = $odo;
        $f['log_odometer'] = log1p($odo);
        $f['sqrt_odometer'] = sqrt($odo);
        $f['mileage_category_numeric'] = self::cut($odo, [30000, 60000, 100000, 150000, 200000], [0, 1, 2, 3, 4, 5]);
        $f['low_mileage'] = self::b($odo <= 50000);
        $f['high_mileage'] = self::b($odo >= 100000);
        $f['very_high_mileage'] = self::b($odo >= 150000);
        $mpy = $odo / max($age, 1.0);
        $f['mileage_per_year'] = $mpy;
        $f['low_mileage_for_age'] = self::b($mpy < 10000);
        $f['high_mileage_for_age'] = self::b($mpy > 15000);
        $f['mileage_age_interaction'] = $odo * $age;
        // --- 6.3 manufacturer (6)
        $m = $txt['manufacturer'];
        $f['is_luxury'] = self::b(in_array($m, self::LUXURY, true));
        $f['is_reliable'] = self::b(in_array($m, self::RELIABLE, true));
        $f['is_american'] = self::b(in_array($m, self::AMERICAN, true));
        $f['is_european'] = self::b(in_array($m, self::EUROPEAN, true));
        $f['is_japanese'] = self::b(in_array($m, self::JAPANESE, true));
        $f['brand_tier_numeric'] = $f['is_luxury'] === 1.0 ? 3.0 : ($f['is_reliable'] === 1.0 ? 2.0 : 1.0);
        // --- 6.4 condition / fuel / transmission / body / title / drive / engine
        $cond = self::CONDITION_MAP[$txt['condition']] ?? null;
        $f['condition_numeric'] = $cond === null ? -1.0 : (float) $cond;
        $f['condition_missing'] = self::b($cond === null);
        $f['is_excellent_or_better'] = self::b($cond !== null && $cond >= 3);
        $f['cylinders'] = $cyl;
        $f['cylinders_missing'] = self::b(is_nan($cyl));
        foreach (['gas', 'diesel', 'hybrid', 'electric'] as $fu) {
            $f["fuel_$fu"] = self::b($txt['fuel'] === $fu);
        }
        $f['is_automatic'] = self::b($txt['transmission'] === 'automatic');
        $f['is_manual'] = self::b($txt['transmission'] === 'manual');
        $t = $txt['type'];
        $f['type_suv'] = self::b($t === 'suv');
        $f['type_sedan'] = self::b($t === 'sedan');
        $f['type_truck'] = self::b(in_array($t, ['truck', 'pickup'], true));
        $f['type_coupe_convertible'] = self::b(in_array($t, ['coupe', 'convertible'], true));
        $f['type_van'] = self::b(in_array($t, ['van', 'mini-van', 'minivan'], true));
        $f['type_hatch_wagon'] = self::b(in_array($t, ['hatchback', 'wagon'], true));
        $ts = $txt['title_status'];
        $f['clean_title'] = self::b($ts === 'clean');
        $f['salvage_or_rebuilt'] = self::b(in_array($ts, ['salvage', 'rebuilt', 'parts only'], true));
        $f['lien_title'] = self::b($ts === 'lien');
        $dr = $txt['drive'];
        $f['drive_4wd'] = self::b($dr === '4wd');
        $f['drive_fwd'] = self::b($dr === 'fwd');
        $f['drive_rwd'] = self::b($dr === 'rwd');

        $out = [];
        foreach (self::NAMES as $name) {
            $out[] = (float) $f[$name];
        }
        return $out;
    }

    private static function b(bool $v): float
    {
        return $v ? 1.0 : 0.0;
    }

    /** pd.cut with right-closed bins: value <= edges[i] -> labels[i], else the last label. */
    private static function cut(float $v, array $edges, array $labels): float
    {
        foreach ($edges as $i => $edge) {
            if ($v <= $edge) {
                return (float) $labels[$i];
            }
        }
        return (float) $labels[count($labels) - 1];
    }

    /** Text field -> trimmed lower-case string ("" when missing), like pandas str.strip().str.lower(). */
    private static function lower(mixed $v): string
    {
        return mb_strtolower(trim(self::str($v)));
    }

    /** "6 cylinders" -> 6.0; NAN when there is no number. */
    private static function cylinders(mixed $v): float
    {
        if ($v === null) {
            return NAN;
        }
        return preg_match('/(\d+)/', self::str($v), $m) ? (float) $m[1] : NAN;
    }

    /** String form of a JSON value, matching Python's str() for the scalar types JSON can carry. */
    private static function str(mixed $v): string
    {
        return match (true) {
            $v === null => '',
            is_bool($v) => $v ? 'True' : 'False',
            is_float($v) => self::pyFloat($v),
            is_scalar($v) => (string) $v,
            default => '',
        };
    }

    private static function pyFloat(float $v): string
    {
        $s = json_encode($v, JSON_PRESERVE_ZERO_FRACTION);
        return is_string($s) ? $s : (string) $v;
    }
}
