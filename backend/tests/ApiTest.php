<?php
declare(strict_types=1);

namespace VehicleApi\Tests;

use PHPUnit\Framework\TestCase;
use VehicleApi\App;

/** API smoke tests run in CI (same checks as the old pytest suite). */
final class ApiTest extends TestCase
{
    private static App $app;

    public static function setUpBeforeClass(): void
    {
        self::$app = App::fromEnv();
    }

    private function get(string $path): array
    {
        return self::call('GET', $path);
    }

    private function post(string $path, mixed $json): array
    {
        return self::call('POST', $path, json_encode($json));
    }

    private static function call(string $method, string $path, string $body = '', string $ctype = 'application/json'): array
    {
        [$status, , $out] = self::$app->handle($method, $path, ['content-type' => $ctype], $body);
        return [$status, json_decode($out, true)];
    }

    public function testHealth(): void
    {
        [$status, $json] = $this->get('/api/health');
        $this->assertSame(200, $status);
        $this->assertSame('ok', $json['status']);
        $this->assertSame(['Budget', 'Mid-Range', 'Premium', 'Luxury'], $json['classes']);
    }

    public function testPredictReturnsSegment(): void
    {
        [$status, $json] = $this->post('/api/predict', ['year' => 2018, 'odometer' => 35000, 'manufacturer' => 'bmw',
            'condition' => 'excellent', 'fuel' => 'gas', 'type' => 'sedan', 'transmission' => 'automatic',
            'title_status' => 'clean']);
        $this->assertSame(200, $status);
        $this->assertContains($json['segment'], ['Budget', 'Mid-Range', 'Premium', 'Luxury']);
        $this->assertEqualsWithDelta(1.0, array_sum($json['probabilities']), 1e-3);
    }

    public function testOldHighMileageIsCheaperThanNew(): void
    {
        [, $old] = $this->post('/api/predict', ['year' => 2002, 'odometer' => 220000]);
        [, $new] = $this->post('/api/predict', ['year' => 2020, 'odometer' => 10000, 'type' => 'pickup']);
        $this->assertGreaterThan($new['probabilities']['Budget'], $old['probabilities']['Budget']);
    }

    public function testBadInputRejected(): void
    {
        $this->assertSame(400, $this->post('/api/predict', ['odometer' => 1000])[0]);
        $this->assertSame(400, self::call('POST', '/api/predict', 'x')[0]);
        $this->assertSame(400, self::call('POST', '/api/predict', '[1, 2]')[0]);
        $this->assertSame(400, $this->post('/api/predict', ['year' => 2023, 'odometer' => 1])[0]);
        $this->assertSame(400, $this->post('/api/predict', ['year' => 2010, 'odometer' => -1])[0]);
    }

    public function testMetrics(): void
    {
        [$status, $json] = $this->get('/api/metrics');
        $this->assertSame(200, $status);
        $this->assertArrayHasKey('XGBoost', $json['models']);
        $this->assertCount(10, $json['xgb_importance']);
    }

    public function testCorsAllowsFrontendOrigin(): void
    {
        [$status, $headers] = self::$app->handle('OPTIONS', '/api/predict', ['origin' => 'http://localhost:4200',
            'access-control-request-headers' => 'content-type']);
        $this->assertSame(200, $status);
        $this->assertSame('http://localhost:4200', $headers['Access-Control-Allow-Origin']);
        [, $headers] = self::$app->handle('GET', '/api/health', ['origin' => 'http://evil.example']);
        $this->assertArrayNotHasKey('Access-Control-Allow-Origin', $headers);
    }

    public function testUnknownRouteIs404(): void
    {
        $this->assertSame(404, $this->get('/nope')[0]);
        $this->assertSame(405, $this->get('/api/predict')[0]);
    }
}
