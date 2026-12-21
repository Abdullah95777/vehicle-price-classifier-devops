<?php
declare(strict_types=1);

namespace VehicleApi;

/**
 * REST API serving the Craigslist price-segment XGBoost model (Lab 13).
 * Same routes, JSON and status codes as the earlier Flask backend.
 *
 * handle() is pure (request in, response out) so the PHPUnit tests can call it
 * directly; public/index.php wires it to the PHP web server.
 */
final class App
{
    private const ROUTES = [
        '/' => ['GET'],
        '/api/health' => ['GET'],
        '/api/metrics' => ['GET'],
        '/api/predict' => ['POST'],
    ];

    private ?Model $model = null;

    /** @param list<string> $corsOrigins */
    public function __construct(
        private readonly string $modelPath,
        private readonly string $metricsPath,
        private readonly array $corsOrigins = ['http://localhost:4200'],
    ) {
    }

    public static function fromEnv(): self
    {
        $base = dirname(__DIR__);
        return new self(
            getenv('MODEL_PATH') ?: "$base/model/model.json",
            getenv('METRICS_PATH') ?: "$base/model/metrics.json",
            explode(',', getenv('CORS_ORIGINS') ?: 'http://localhost:4200'),
        );
    }

    /**
     * @param array<string, string> $headers request headers, lower-case names
     * @return array{0: int, 1: array<string, string>, 2: string} status, headers, body
     */
    public function handle(string $method, string $path, array $headers = [], string $body = ''): array
    {
        $method = strtoupper($method);
        $path = '/' . trim(parse_url($path, PHP_URL_PATH) ?: '/', '/');
        $allowed = self::ROUTES[$path] ?? null;

        if ($allowed === null) {
            [$status, $out] = [404, ['error' => 'Not found']];
        } elseif ($method === 'OPTIONS') {
            return [200, $this->cors($headers, $allowed, true), ''];
        } elseif (!in_array($method, $allowed, true) && !($method === 'HEAD' && $allowed === ['GET'])) {
            [$status, $out] = [405, ['error' => 'Method not allowed']];
        } else {
            [$status, $out] = match ($path) {
                '/' => [200, ['message' => 'Vehicle Price Segment API',
                    'endpoints' => ['/api/health', '/api/metrics', '/api/predict']]],
                '/api/health' => $this->health(),
                '/api/metrics' => $this->metrics(),
                '/api/predict' => $this->predict($headers, $body),
            };
        }
        $respHeaders = ['Content-Type' => 'application/json'] + $this->cors($headers, $allowed ?? [], false);
        return [$status, $respHeaders, self::json($out) . "\n"];
    }

    private function health(): array
    {
        return [200, ['status' => 'ok', 'model' => 'XGBoost', 'classes' => $this->model()->classes]];
    }

    private function metrics(): array
    {
        $m = json_decode((string) file_get_contents($this->metricsPath), true, 512, JSON_THROW_ON_ERROR);
        $keep = [];
        foreach (['data', 'reported', 'xgb_cv_accuracy', 'selected_features'] as $k) {
            if (array_key_exists($k, $m)) {
                $keep[$k] = $m[$k];
            }
        }
        $keep['models'] = [];
        foreach ($m['models'] as $name => $v) {
            $keep['models'][$name] = ['test' => $v['test'], 'overfit_gap' => $v['overfit_gap']];
        }
        $keep['xgb_importance'] = array_slice($m['xgb_importance'] ?? [], 0, 10);
        return [200, $keep];
    }

    private function predict(array $headers, string $body): array
    {
        // Like Flask's request.get_json(silent=True): only a JSON content type, and it must be an object.
        $mime = strtolower(trim(explode(';', $headers['content-type'] ?? '')[0]));
        $isJson = $mime === 'application/json' || (str_starts_with($mime, 'application/') && str_ends_with($mime, '+json'));
        if (!$isJson || !(json_decode($body) instanceof \stdClass)) {
            return [400, ['error' => 'Send a JSON object with vehicle fields.']];
        }
        $data = json_decode($body, true);
        $year = self::toInt($data['year'] ?? null);
        $odometer = self::toFloat($data['odometer'] ?? null);
        if ($year === null || $odometer === null) {
            return [400, ['error' => "'year' and 'odometer' are required numbers."]];
        }
        if ($year < 1900 || $year > 2022 || $odometer < 0) {
            return [400, ['error' => 'year must be 1900-2022 and odometer >= 0.']];
        }
        $row = [];
        foreach (Features::RAW_INPUTS as $k) {
            $row[$k] = $data[$k] ?? null;
        }
        $row['year'] = $year;
        $row['odometer'] = $odometer;

        $model = $this->model();
        $proba = $model->predictProba(Features::engineer($row));
        $best = array_keys($proba, max($proba), true)[0];
        $probs = [];
        foreach ($model->classes as $i => $c) {
            $probs[$c] = round($proba[$i], 4);
        }
        return [200, ['segment' => $model->classes[$best], 'confidence' => round($proba[$best], 4),
            'probabilities' => $probs]];
    }

    private function model(): Model
    {
        return $this->model ??= new Model($this->modelPath);
    }

    /** Python int(): ints, finite floats (truncated), booleans and integer strings. */
    private static function toInt(mixed $v): ?int
    {
        return match (true) {
            is_int($v) => $v,
            is_bool($v) => (int) $v,
            is_float($v) => is_finite($v) ? (int) max(min($v, 1e18), -1e18) : null,
            is_string($v) && preg_match('/^\s*[+-]?\d+(_\d+)*\s*$/', $v) === 1 => (int) str_replace('_', '', $v),
            default => null,
        };
    }

    /** Python float(): numbers, booleans and numeric strings. */
    private static function toFloat(mixed $v): ?float
    {
        return match (true) {
            is_int($v), is_bool($v) => (float) $v,
            is_float($v) => is_finite($v) ? $v : null,
            is_string($v) && is_numeric(trim($v)) => (float) trim($v),
            default => null,
        };
    }

    /** CORS headers, as flask-cors sent them: echo an allowed Origin, answer preflights. */
    private function cors(array $headers, array $methods, bool $preflight): array
    {
        $origin = $headers['origin'] ?? null;
        $out = [];
        if ($origin !== null && (in_array('*', $this->corsOrigins, true) || in_array($origin, $this->corsOrigins, true))) {
            $out['Access-Control-Allow-Origin'] = in_array('*', $this->corsOrigins, true) ? '*' : $origin;
            $out['Vary'] = 'Origin';
            if ($preflight) {
                $out['Access-Control-Allow-Methods'] = implode(', ', array_merge($methods, ['OPTIONS']));
                if (isset($headers['access-control-request-headers'])) {
                    $out['Access-Control-Allow-Headers'] = $headers['access-control-request-headers'];
                }
            }
        }
        return $out;
    }

    /** JSON with keys sorted (as Flask's jsonify does) and floats kept as floats. */
    private static function json(mixed $v): string
    {
        return json_encode(self::sortKeys($v), JSON_UNESCAPED_SLASHES | JSON_PRESERVE_ZERO_FRACTION | JSON_THROW_ON_ERROR);
    }

    private static function sortKeys(mixed $v): mixed
    {
        if (!is_array($v)) {
            return $v;
        }
        $v = array_map(self::sortKeys(...), $v);
        if (!array_is_list($v)) {
            ksort($v, SORT_STRING);
        }
        return $v;
    }
}
