import request from 'supertest';
import { faker } from '@faker-js/faker';
import app from '../../../index'; // Adjust path as needed

// Helper functions
const generateValidPassword = (): string => {
  const lowercase = faker.string.alpha({ length: 2, casing: 'lower' });
  const uppercase = faker.string.alpha({ length: 2, casing: 'upper' });
  const numbers = faker.string.numeric(2);
  const special = faker.helpers.arrayElement(['@', '$', '!', '%', '*', '?', '&']);
  const additional = faker.string.alphanumeric(3);
  
  return faker.helpers.shuffle([...lowercase, ...uppercase, ...numbers, special, ...additional]).join('');
};

const generateSignupData = (role: 'STUDENT' | 'BUSINESS' | 'ADMIN' | 'STAFF' | 'USER' = 'USER') => ({
  email: faker.internet.email(),
  password: generateValidPassword(),
  phone: faker.phone.number(),
  role,
  authProvider: 'EMAIL' as const
});

describe('Auth Signup Endpoint', () => {

  describe('Successful Signups', () => {
    
    test('should create a STUDENT user successfully', async () => {
      const userData = generateSignupData('STUDENT');
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData)
        .expect(201);

      expect(response.body).toMatchObject({
        success: true,
        message: expect.any(String),
        data: {
          user: {
            id: expect.any(String),
            email: userData.email,
            role: 'STUDENT'
          },
          tokens: {
            accessToken: expect.any(String),
            refreshToken: expect.any(String)
          }
        }
      });
    });

    test('should create a BUSINESS user successfully', async () => {
      const userData = generateSignupData('BUSINESS');
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData)
        .expect(201);

      expect(response.body.data.user.role).toBe('BUSINESS');
    });

    test('should create an ADMIN user successfully', async () => {
      const userData = generateSignupData('ADMIN');
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData)
        .expect(201);

      expect(response.body.data.user.role).toBe('ADMIN');
    });

    test('should create a STAFF user successfully', async () => {
      const userData = generateSignupData('STAFF');
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData)
        .expect(201);

      expect(response.body.data.user.role).toBe('STAFF');
    });

    test('should create a regular USER successfully', async () => {
      const userData = generateSignupData('USER');
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData)
        .expect(201);

      expect(response.body.data.user.role).toBe('USER');
    });

    test('should handle optional phone field', async () => {
      const userData = generateSignupData('USER');
      const userDataWithoutPhone = {
        email: userData.email,
        password: userData.password,
        role: userData.role,
        authProvider: userData.authProvider
      };
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userDataWithoutPhone)
        .expect(201);

      expect(response.body.success).toBe(true);
    });
  });

  describe('Validation Errors', () => {
    
    test('should reject invalid email format', async () => {
      const userData = generateSignupData();
      userData.email = 'invalid-email';
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData)
        .expect(400);

      expect(response.body.success).toBe(false);
      expect(response.body.message).toContain('email');
    });

    test('should reject weak password', async () => {
      const userData = generateSignupData();
      userData.password = '123456'; // Too weak
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData)
        .expect(400);

      expect(response.body.success).toBe(false);
      expect(response.body.message).toContain('password');
    });

    test('should reject password without uppercase', async () => {
      const userData = generateSignupData();
      userData.password = 'lowercase123!';
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData)
        .expect(400);

      expect(response.body.success).toBe(false);
    });

    test('should reject password without lowercase', async () => {
      const userData = generateSignupData();
      userData.password = 'UPPERCASE123!';
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData)
        .expect(400);

      expect(response.body.success).toBe(false);
    });

    test('should reject password without numbers', async () => {
      const userData = generateSignupData();
      userData.password = 'NoNumbers!';
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData)
        .expect(400);

      expect(response.body.success).toBe(false);
    });

    test('should reject password without special characters', async () => {
      const userData = generateSignupData();
      userData.password = 'NoSpecialChars123';
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData)
        .expect(400);

      expect(response.body.success).toBe(false);
    });

    test('should reject invalid role', async () => {
      const userData = generateSignupData();
      (userData as any).role = 'INVALID_ROLE';
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData)
        .expect(400);

      expect(response.body.success).toBe(false);
    });

    test('should reject missing required fields', async () => {
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send({})
        .expect(400);

      expect(response.body.success).toBe(false);
    });

    test('should reject duplicate email', async () => {
      const userData = generateSignupData();
      
      // First signup should succeed
      await request(app)
        .post('/api/v1/auth/register')
        .send(userData)
        .expect(201);

      // Second signup with same email should fail
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData)
        .expect(400);

      expect(response.body.success).toBe(false);
      expect(response.body.message).toContain('already exists');
    });
  });

  describe('Load Testing Scenarios', () => {
    
    test('should handle multiple STUDENT signups', async () => {
      const promises = Array.from({ length: 10 }, () => {
        const userData = generateSignupData('STUDENT');
        return request(app)
          .post('/api/v1/auth/register')
          .send(userData);
      });

      const responses = await Promise.allSettled(promises);
      const successful = responses.filter(r => r.status === 'fulfilled' && r.value.status === 201);
      
      expect(successful.length).toBeGreaterThan(8); // Allow for some failures due to timing
    });

    test('should handle multiple BUSINESS signups', async () => {
      const promises = Array.from({ length: 5 }, () => {
        const userData = generateSignupData('BUSINESS');
        return request(app)
          .post('/api/v1/auth/register')
          .send(userData);
      });

      const responses = await Promise.allSettled(promises);
      const successful = responses.filter(r => r.status === 'fulfilled' && r.value.status === 201);
      
      expect(successful.length).toBeGreaterThan(3);
    });

    test('should handle mixed role signups concurrently', async () => {
      const roles: Array<'STUDENT' | 'BUSINESS' | 'ADMIN' | 'STAFF' | 'USER'> = 
        ['STUDENT', 'BUSINESS', 'ADMIN', 'STAFF', 'USER'];
      
      const promises = roles.map(role => {
        const userData = generateSignupData(role);
        return request(app)
          .post('/api/v1/auth/register')
          .send(userData);
      });

      const responses = await Promise.allSettled(promises);
      const successful = responses.filter(r => r.status === 'fulfilled' && r.value.status === 201);
      
      expect(successful.length).toBe(5);
    });
  });

  describe('Edge Cases', () => {
    
    test('should handle very long email addresses', async () => {
      const userData = generateSignupData();
      userData.email = `${'a'.repeat(50)}@${'b'.repeat(50)}.com`;
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData);

      // Should either succeed or fail gracefully
      expect([200, 201, 400]).toContain(response.status);
    });

    test('should handle email with special characters', async () => {
      const userData = generateSignupData();
      userData.email = 'test+tag@test-domain.co.uk';
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData)
        .expect(201);

      expect(response.body.success).toBe(true);
    });

    test('should handle maximum length password', async () => {
      const userData = generateSignupData();
      userData.password = 'A1!' + 'a'.repeat(100); // Very long but valid password
      
      const response = await request(app)
        .post('/api/v1/auth/register')
        .send(userData);

      expect([200, 201, 400]).toContain(response.status);
    });
  });
});

describe('Signup Performance Tests', () => {
  
  test('should complete signup within reasonable time', async () => {
    const userData = generateSignupData();
    const startTime = Date.now();
    
    const response = await request(app)
      .post('/auth/register')
      .send(userData)
      .expect(201);

    const endTime = Date.now();
    const duration = endTime - startTime;
    
    expect(duration).toBeLessThan(5000); // Should complete within 5 seconds
    expect(response.body.success).toBe(true);
  });
});
