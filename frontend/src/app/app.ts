import { Component, OnInit, inject, signal } from '@angular/core';
import { DecimalPipe, PercentPipe } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { HttpClient } from '@angular/common/http';

// The browser runs on the host, so it calls the PHP API through the published host port.
export const API_URL = 'http://localhost:5000';

export interface Prediction {
  segment: string;
  confidence: number;
  probabilities: Record<string, number>;
}

interface ModelRow {
  name: string;
  test: Record<string, number>;
  overfit_gap: number;
  reported: Record<string, number>;
}

@Component({
  selector: 'app-root',
  imports: [FormsModule, PercentPipe, DecimalPipe],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App implements OnInit {
  private http = inject(HttpClient);

  readonly classes = ['Budget', 'Mid-Range', 'Premium', 'Luxury'];
  readonly manufacturers = ['ford', 'chevrolet', 'toyota', 'honda', 'nissan', 'jeep', 'ram', 'gmc',
    'bmw', 'mercedes-benz', 'audi', 'lexus', 'hyundai', 'kia', 'subaru', 'volkswagen', 'tesla', 'porsche'];
  readonly conditions = ['new', 'like new', 'excellent', 'good', 'fair', 'salvage'];
  readonly fuels = ['gas', 'diesel', 'hybrid', 'electric', 'other'];
  readonly types = ['sedan', 'SUV', 'pickup', 'truck', 'coupe', 'convertible', 'hatchback', 'wagon', 'van', 'mini-van'];
  readonly titles = ['clean', 'rebuilt', 'salvage', 'lien', 'missing', 'parts only'];

  vehicle = {
    year: 2016, odometer: 60000, manufacturer: 'toyota', condition: 'excellent', cylinders: '4 cylinders',
    fuel: 'gas', title_status: 'clean', transmission: 'automatic', drive: 'fwd', type: 'sedan',
  };

  prediction = signal<Prediction | null>(null);
  error = signal('');
  loading = signal(false);
  backendStatus = signal('checking…');
  models = signal<ModelRow[]>([]);
  dataInfo = signal<Record<string, unknown> | null>(null);

  ngOnInit() {
    this.http.get<{ status: string }>(`${API_URL}/api/health`).subscribe({
      next: (r) => this.backendStatus.set(r.status === 'ok' ? 'connected' : r.status),
      error: () => this.backendStatus.set('unreachable'),
    });
    this.http.get<any>(`${API_URL}/api/metrics`).subscribe({
      next: (m) => {
        this.dataInfo.set(m.data);
        this.models.set(Object.entries(m.models).map(([name, v]: [string, any]) => ({
          name, test: v.test, overfit_gap: v.overfit_gap, reported: m.reported?.[name] ?? {},
        })));
      },
    });
  }

  predict() {
    this.loading.set(true);
    this.error.set('');
    this.http.post<Prediction>(`${API_URL}/api/predict`, this.vehicle).subscribe({
      next: (r) => { this.prediction.set(r); this.loading.set(false); },
      error: (e) => {
        this.error.set(e?.error?.error ?? 'Unable to connect to PHP backend!');
        this.prediction.set(null);
        this.loading.set(false);
      },
    });
  }
}
