import { Request, Response } from 'express';
import { AuthController } from '../auth.controller';
import { Role } from '@prisma/client';
import { AuthService } from '../auth.service';

// Mock the AuthService
jest.mock('../services/auth.service');

describe('AuthController', () => {
  let mockRequest: Partial<Request>;
  let mockResponse: Partial<Response>;
  let mockNext: jest.Mock;

  beforeEach(() => {
    mockRequest = {
      body: {},
      context: {
        requestId: 'test-request-id',
        timestamp: Date.now(),
      },
    };
    mockResponse = {
      status: jest.fn().mockReturnThis(),
      json: jest.fn().mockReturnThis(),
    };
    mockNext = jest.fn();
  });

  afterEach(() => {
    jest.clearAllMocks();
  });

  describe('register', () => {
    const registerData = {
      fullName: 'Test User',
      email: 'test@example.com',
      password: 'Password123!',
      phone: '+1234567890',
    };

    it('should register a new user successfully', async () => {
      const expectedResponse = {
        user: {
          id: 'user-id',
          email: registerData.email,
          fullName: registerData.fullName,
          role: Role.USER,
        },
        tokens: {
          accessToken: 'access-token',
          refreshToken: 'refresh-token',
        },
      };

      mockRequest.body = registerData;
      (AuthService.register as jest.Mock).mockResolvedValue(expectedResponse);

      await AuthController.register(
        mockRequest as Request,
        mockResponse as Response,
        mockNext
      );

      expect(AuthService.register).toHaveBeenCalledWith(registerData);
      expect(mockResponse.status).toHaveBeenCalledWith(201);
      expect(mockResponse.json).toHaveBeenCalledWith(expectedResponse);
    });

    it('should handle registration errors', async () => {
      const error = new Error('Email already exists');
      mockRequest.body = registerData;
      (AuthService.register as jest.Mock).mockRejectedValue(error);

      await AuthController.register(
        mockRequest as Request,
        mockResponse as Response,
        mockNext
      );

      expect(AuthService.register).toHaveBeenCalledWith(registerData);
      expect(mockNext).toHaveBeenCalledWith(error);
    });
  });

  describe('login', () => {
    const loginData = {
      email: 'test@example.com',
      password: 'Password123!',
    };

    it('should login user successfully', async () => {
      const expectedResponse = {
        user: {
          id: 'user-id',
          email: loginData.email,
          fullName: 'Test User',
          role: Role.USER,
        },
        tokens: {
          accessToken: 'access-token',
          refreshToken: 'refresh-token',
        },
      };

      mockRequest.body = loginData;
      (AuthService.login as jest.Mock).mockResolvedValue(expectedResponse);

      await AuthController.login(
        mockRequest as Request,
        mockResponse as Response,
        mockNext
      );

      expect(AuthService.login).toHaveBeenCalledWith(loginData);
      expect(mockResponse.json).toHaveBeenCalledWith(expectedResponse);
    });

    it('should handle login errors', async () => {
      const error = new Error('Invalid credentials');
      mockRequest.body = loginData;
      (AuthService.login as jest.Mock).mockRejectedValue(error);

      await AuthController.login(
        mockRequest as Request,
        mockResponse as Response,
        mockNext
      );

      expect(AuthService.login).toHaveBeenCalledWith(loginData);
      expect(mockNext).toHaveBeenCalledWith(error);
    });
  });

  describe('changePassword', () => {
    const changePasswordData = {
      oldPassword: 'OldPassword123!',
      newPassword: 'NewPassword123!',
    };

    it('should change password successfully', async () => {
      mockRequest.body = changePasswordData;
      mockRequest.context = {
        ...mockRequest.context,
        user: {
          userId: 'user-id',
          email: 'test@example.com',
          role: Role.USER,
          isActive: true,
        },
      };

      await AuthController.changePassword(
        mockRequest as Request,
        mockResponse as Response,
        mockNext
      );

      expect(AuthService.changePassword).toHaveBeenCalledWith(
        'user-id',
        changePasswordData
      );
      expect(mockResponse.json).toHaveBeenCalledWith({
        message: 'Password changed successfully',
      });
    });

    it('should handle unauthorized password change', async () => {
      mockRequest.body = changePasswordData;
      mockRequest.context = {
        ...mockRequest.context,
        user: undefined,
      };

      await AuthController.changePassword(
        mockRequest as Request,
        mockResponse as Response,
        mockNext
      );

      expect(mockResponse.status).toHaveBeenCalledWith(401);
      expect(mockResponse.json).toHaveBeenCalledWith({
        message: 'Authentication required',
      });
    });
  });

  describe('logout', () => {
    it('should logout successfully', async () => {
      mockRequest.body = { refreshToken: 'refresh-token' };
      mockRequest.context = {
        ...mockRequest.context,
        user: {
          userId: 'user-id',
          email: 'test@example.com',
          role: Role.USER,
          isActive: true,
        },
      };

      await AuthController.logout(
        mockRequest as Request,
        mockResponse as Response,
        mockNext
      );

      expect(AuthService.logout).toHaveBeenCalledWith(
        'user-id',
        'refresh-token'
      );
      expect(mockResponse.json).toHaveBeenCalledWith({
        message: 'Logged out successfully',
      });
    });

    it('should handle unauthorized logout', async () => {
      mockRequest.body = { refreshToken: 'refresh-token' };
      mockRequest.context = {
        ...mockRequest.context,
        user: undefined,
      };

      await AuthController.logout(
        mockRequest as Request,
        mockResponse as Response,
        mockNext
      );

      expect(mockResponse.status).toHaveBeenCalledWith(401);
      expect(mockResponse.json).toHaveBeenCalledWith({
        message: 'Authentication required',
      });
    });

    it('should handle missing refresh token', async () => {
      mockRequest.body = {};
      mockRequest.context = {
        ...mockRequest.context,
        user: {
          userId: 'user-id',
          email: 'test@example.com',
          role: Role.USER,
          isActive: true,
        },
      };

      await AuthController.logout(
        mockRequest as Request,
        mockResponse as Response,
        mockNext
      );

      expect(mockResponse.status).toHaveBeenCalledWith(400);
      expect(mockResponse.json).toHaveBeenCalledWith({
        message: 'Refresh token is required',
      });
    });
  });
}); 