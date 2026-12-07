import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { App, API_URL } from './app';

describe('App', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [App],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    }).compileComponents();
  });

  it('renders the title', async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('h1')?.textContent).toContain('Price Segment Classifier');
  });

  it('posts the vehicle to /api/predict and shows the segment', async () => {
    const fixture = TestBed.createComponent(App);
    const http = TestBed.inject(HttpTestingController);
    fixture.detectChanges();
    http.expectOne(`${API_URL}/api/health`).flush({ status: 'ok' });
    http.expectOne(`${API_URL}/api/metrics`).flush({ data: {}, models: {}, reported: {} });

    fixture.componentInstance.predict();
    const req = http.expectOne(`${API_URL}/api/predict`);
    expect(req.request.method).toBe('POST');
    req.flush({ segment: 'Premium', confidence: 0.6,
      probabilities: { Budget: 0.1, 'Mid-Range': 0.2, Premium: 0.6, Luxury: 0.1 } });
    await fixture.whenStable();
    fixture.detectChanges();
    expect((fixture.nativeElement as HTMLElement).textContent).toContain('Premium');
    http.verify();
  });
});
